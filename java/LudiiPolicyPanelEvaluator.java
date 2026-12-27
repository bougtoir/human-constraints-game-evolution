import java.io.BufferedReader;
import java.io.BufferedWriter;
import java.io.File;
import java.io.FileReader;
import java.io.FileWriter;
import java.nio.ByteBuffer;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Random;

import game.Game;
import main.collections.FastArrayList;
import other.AI;
import other.GameLoader;
import other.context.Context;
import other.move.Move;
import other.trial.Trial;
import search.mcts.MCTS;

/**
 * Gate 1.5 deterministic per-episode policy & censoring evaluator on unmodified Ludii v1.3.14.
 *
 * Key design properties:
 *   - Per-episode seed = SHA-256(instance_id + "|" + policy + "|" + episode_idx + "|" + base_seed)[:8]
 *     (completely independent of worker count or manifest ordering).
 *   - Fixed-iteration UCT (selectAction with maxSeconds=-1.0, maxIterations=uctIters) so playout
 *     decisions do not depend on wall-clock speed; wall-clock cap is tracked strictly as safety guard.
 *   - Note on engine RNG: Random playout uses our deterministic java.util.Random(epSeed);
 *     Ludii's built-in MCTS.createUCT() uses Ludii's internal ThreadLocalRandom during rollouts,
 *     which is explicitly documented in POLICY_AND_CENSORING_REPORT.md.
 *   - Records per-episode logs (completed / ply_cap / timed_out / not_started) and phase-stratified
 *     + episode-balanced branching summaries.
 */
public class LudiiPolicyPanelEvaluator {

    private static long deriveEpisodeSeed(String instanceId, String policy, int epIdx, long baseSeed) throws Exception {
        MessageDigest md = MessageDigest.getInstance("SHA-256");
        String key = instanceId + "|" + policy + "|" + epIdx + "|" + baseSeed;
        byte[] dig = md.digest(key.getBytes(StandardCharsets.UTF_8));
        return ByteBuffer.wrap(dig, 0, 8).getLong();
    }

    private static String normalizeRelPath(String p) {
        String s = p.replace("\\", "/");
        int idx = s.indexOf("Common/res/lud/");
        return (idx >= 0) ? s.substring(idx + "Common/res/lud/".length()) : s;
    }

    private static String csvEsc(String s) {
        if (s == null) return "";
        String c = s.replace("\n", " ").replace("\r", " ");
        if (c.contains(",") || c.contains("\"")) return "\"" + c.replace("\"", "\"\"") + "\"";
        return c;
    }

    private static double meanInt(List<Integer> xs) {
        if (xs.isEmpty()) return Double.NaN;
        double s = 0.0;
        for (int x : xs) s += x;
        return s / xs.size();
    }

    private static double meanDbl(List<Double> xs) {
        if (xs.isEmpty()) return Double.NaN;
        double s = 0.0;
        int n = 0;
        for (double x : xs) {
            if (!Double.isNaN(x)) { s += x; n++; }
        }
        return (n == 0) ? Double.NaN : s / n;
    }

    private static double medianInt(List<Integer> xs) {
        if (xs.isEmpty()) return Double.NaN;
        List<Integer> c = new ArrayList<>(xs);
        Collections.sort(c);
        int n = c.size();
        return (n % 2 == 1) ? c.get(n / 2) : 0.5 * (c.get(n / 2 - 1) + c.get(n / 2));
    }

    private static double medianDbl(List<Double> xs) {
        List<Double> c = new ArrayList<>();
        for (double x : xs) if (!Double.isNaN(x)) c.add(x);
        if (c.isEmpty()) return Double.NaN;
        Collections.sort(c);
        int n = c.size();
        return (n % 2 == 1) ? c.get(n / 2) : 0.5 * (c.get(n / 2 - 1) + c.get(n / 2));
    }

    private static String fmt(double v) {
        if (Double.isNaN(v) || Double.isInfinite(v)) return "";
        return String.format(java.util.Locale.US, "%.4f", v);
    }

    private static class PolicySummary {
        int nReq, nComp, nCens, nTimedOut, nNotStarted;
        List<Integer> allBfs = new ArrayList<>();
        List<Integer> lens = new ArrayList<>();
        List<Double> epMeans = new ArrayList<>();
        List<Double> epMedians = new ArrayList<>();
        List<Double> epEarly = new ArrayList<>();
        List<Double> epMid = new ArrayList<>();
        List<Double> epLate = new ArrayList<>();
        double initBf = Double.NaN;
    }

    private static PolicySummary runPolicy(
        Game g, String id, String policy, int nEpisodes, int maxPlies,
        int uctIters, long perGameMs, long baseSeed, BufferedWriter epWriter
    ) throws Exception {
        PolicySummary ps = new PolicySummary();
        ps.nReq = nEpisodes;
        long deadline = System.currentTimeMillis() + perGameMs;

        for (int ep = 0; ep < nEpisodes; ep++) {
            long epSeed = deriveEpisodeSeed(id, policy, ep, baseSeed);
            if (ep > 0 && System.currentTimeMillis() > deadline) {
                ps.nNotStarted++;
                epWriter.write(String.join(",",
                    csvEsc(id), policy, String.valueOf(ep), String.valueOf(epSeed),
                    "not_started", "", "", "", "", "", "", "", ""
                ) + "\n");
                continue;
            }
            Random rng = new Random(epSeed);
            AI ai1 = null, ai2 = null;
            if ("uct".equals(policy)) {
                ai1 = MCTS.createUCT();
                ai2 = MCTS.createUCT();
                ai1.initAI(g, 1);
                ai2.initAI(g, 2);
            }
            Trial trial = new Trial(g);
            Context ctx = new Context(g, trial);
            g.start(ctx);

            int plies = 0;
            boolean hitTimeout = false;
            List<Integer> epBfs = new ArrayList<>();
            List<Integer> earlyBfs = new ArrayList<>();
            List<Integer> midBfs = new ArrayList<>();
            List<Integer> lateBfs = new ArrayList<>();
            double epInit = Double.NaN;

            while (!ctx.trial().over() && plies < maxPlies) {
                if (System.currentTimeMillis() > deadline) {
                    hitTimeout = true;
                    break;
                }
                FastArrayList<Move> ms = g.moves(ctx).moves();
                if (ms == null || ms.isEmpty()) break;
                int bf = ms.size();
                if (plies == 0) {
                    epInit = bf;
                    if (Double.isNaN(ps.initBf)) ps.initBf = bf;
                }
                epBfs.add(bf);
                if (plies < 20) earlyBfs.add(bf);
                else if (plies < 60) midBfs.add(bf);
                else lateBfs.add(bf);

                Move chosen;
                if ("uct".equals(policy)) {
                    int mover = ctx.state().mover();
                    AI active = (mover == 1) ? ai1 : ai2;
                    chosen = active.selectAction(g, new Context(ctx), -1.0, uctIters, -1);
                    if (chosen == null) chosen = ms.get(0);
                } else {
                    chosen = ms.get(rng.nextInt(ms.size()));
                }
                g.apply(ctx, chosen);
                plies++;
            }

            String status;
            String winner = "";
            if (ctx.trial().over()) {
                status = "completed";
                ps.nComp++;
                gnu.trove.list.array.TIntArrayList ws = ctx.winners();
                if (ws == null || ws.isEmpty() || ws.size() > 1) winner = "draw";
                else winner = "P" + ws.get(0);
            } else if (hitTimeout) {
                status = "timed_out";
                ps.nTimedOut++;
            } else {
                status = "ply_cap";
                ps.nCens++;
            }

            double mBf = meanInt(epBfs);
            double medBf = medianInt(epBfs);
            double mEarly = meanInt(earlyBfs);
            double mMid = meanInt(midBfs);
            double mLate = meanInt(lateBfs);

            if (!"timed_out".equals(status) && !epBfs.isEmpty()) {
                ps.allBfs.addAll(epBfs);
                ps.lens.add(plies);
                ps.epMeans.add(mBf);
                ps.epMedians.add(medBf);
                ps.epEarly.add(mEarly);
                ps.epMid.add(mMid);
                ps.epLate.add(mLate);
            }

            epWriter.write(String.join(",",
                csvEsc(id), policy, String.valueOf(ep), String.valueOf(epSeed),
                status, String.valueOf(plies),
                fmt(epInit), fmt(mBf), fmt(medBf), fmt(mEarly), fmt(mMid), fmt(mLate), winner
            ) + "\n");
        }
        return ps;
    }

    public static void main(String[] args) throws Exception {
        String manifestPath = null, outPath = null, epLogPath = null;
        int nRandom = 10, nUct = 4, uctIters = 64, maxPlies = 200;
        long perGameRandomMs = 12000L, perGameUctMs = 20000L, baseSeed = 20261227L;

        for (int i = 0; i < args.length; i++) {
            switch (args[i]) {
                case "--manifest": manifestPath = args[++i]; break;
                case "--out": outPath = args[++i]; break;
                case "--episode-log": epLogPath = args[++i]; break;
                case "--n-random": nRandom = Integer.parseInt(args[++i]); break;
                case "--n-uct": nUct = Integer.parseInt(args[++i]); break;
                case "--uct-iters": uctIters = Integer.parseInt(args[++i]); break;
                case "--max-plies": maxPlies = Integer.parseInt(args[++i]); break;
                case "--per-game-random-ms": perGameRandomMs = Long.parseLong(args[++i]); break;
                case "--per-game-uct-ms": perGameUctMs = Long.parseLong(args[++i]); break;
                case "--seed": baseSeed = Long.parseLong(args[++i]); break;
                default: break;
            }
        }
        if (manifestPath == null || outPath == null || epLogPath == null) {
            System.err.println("Required: --manifest --out --episode-log");
            System.exit(2);
        }

        List<String[]> entries = new ArrayList<>();
        try (BufferedReader br = new BufferedReader(new FileReader(manifestPath))) {
            String line;
            boolean hdr = true;
            while ((line = br.readLine()) != null) {
                if (hdr) { hdr = false; continue; }
                if (line.trim().isEmpty()) continue;
                String[] parts = line.split("\t", -1);
                if (parts.length >= 2) entries.add(parts);
            }
        }

        try (
            BufferedWriter bw = new BufferedWriter(new FileWriter(outPath));
            BufferedWriter ew = new BufferedWriter(new FileWriter(epLogPath))
        ) {
            bw.write(String.join(",",
                "instance_id", "lud_rel_path", "error_stage",
                "rand_req", "rand_comp", "rand_cens", "rand_timed_out", "rand_not_started",
                "rand_bf_init", "rand_bf_move_median", "rand_bf_move_mean",
                "rand_bf_ep_balanced_mean", "rand_bf_ep_balanced_median",
                "rand_bf_early_mean", "rand_bf_mid_mean", "rand_bf_late_mean",
                "rand_rmst_200", "rand_len_median",
                "uct_req", "uct_comp", "uct_cens", "uct_timed_out", "uct_not_started",
                "uct_bf_init", "uct_bf_move_median", "uct_bf_move_mean",
                "uct_bf_ep_balanced_mean", "uct_bf_ep_balanced_median",
                "uct_bf_early_mean", "uct_bf_mid_mean", "uct_bf_late_mean",
                "uct_rmst_200", "uct_len_median"
            ) + "\n");
            ew.write("instance_id,policy,episode_idx,episode_seed,status,plies,ep_bf_init,ep_bf_mean,ep_bf_median,ep_bf_early_1_20,ep_bf_mid_21_60,ep_bf_late_61_200,winner\n");

            int idx = 0;
            for (String[] e : entries) {
                idx++;
                String id = e[0];
                String path = e[1];
                String rel = normalizeRelPath(path);
                String errStage = "NONE";
                PolicySummary rs = new PolicySummary();
                PolicySummary us = new PolicySummary();
                try {
                    Game g = GameLoader.loadGameFromFile(new File(path));
                    if (g == null) {
                        errStage = "COMPILE";
                    } else {
                        rs = runPolicy(g, id, "random", nRandom, maxPlies, 0, perGameRandomMs, baseSeed, ew);
                        if (nUct > 0) {
                            us = runPolicy(g, id, "uct", nUct, maxPlies, uctIters, perGameUctMs, baseSeed, ew);
                        }
                    }
                } catch (Throwable t) {
                    errStage = "PLAYOUT";
                }
                bw.write(String.join(",",
                    csvEsc(id), csvEsc(rel), errStage,
                    String.valueOf(rs.nReq), String.valueOf(rs.nComp), String.valueOf(rs.nCens),
                    String.valueOf(rs.nTimedOut), String.valueOf(rs.nNotStarted),
                    fmt(rs.initBf), fmt(medianInt(rs.allBfs)), fmt(meanInt(rs.allBfs)),
                    fmt(meanDbl(rs.epMeans)), fmt(medianDbl(rs.epMedians)),
                    fmt(meanDbl(rs.epEarly)), fmt(meanDbl(rs.epMid)), fmt(meanDbl(rs.epLate)),
                    fmt(meanInt(rs.lens)), fmt(medianInt(rs.lens)),
                    String.valueOf(us.nReq), String.valueOf(us.nComp), String.valueOf(us.nCens),
                    String.valueOf(us.nTimedOut), String.valueOf(us.nNotStarted),
                    fmt(us.initBf), fmt(medianInt(us.allBfs)), fmt(meanInt(us.allBfs)),
                    fmt(meanDbl(us.epMeans)), fmt(medianDbl(us.epMedians)),
                    fmt(meanDbl(us.epEarly)), fmt(meanDbl(us.epMid)), fmt(meanDbl(us.epLate)),
                    fmt(meanInt(us.lens)), fmt(medianInt(us.lens))
                ) + "\n");
                if (idx % 12 == 0) {
                    bw.flush();
                    ew.flush();
                    System.out.println("PolicyPanel " + idx + "/" + entries.size());
                }
            }
        }
    }
}
