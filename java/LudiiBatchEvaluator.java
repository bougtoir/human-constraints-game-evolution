import java.io.BufferedReader;
import java.io.BufferedWriter;
import java.io.File;
import java.io.FileReader;
import java.io.FileWriter;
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
 * Unmodified Ludii v1.3.14 batch audit and bounded playout evaluator.
 *
 * Modes:
 *   audit   -- verifies official compile, initialization, legal-move generation,
 *              and game properties (players, sites, stochastic, hidden info, simultaneous).
 *   playout -- executes fixed-seed bounded random playouts (and optional UCT playouts)
 *              recording branching distributions, playout length distributions, censoring,
 *              draw/win rates, and rough policy-dependent log10(B^D) approximation.
 */
public class LudiiBatchEvaluator {

    private static String csvEscape(String s) {
        if (s == null) return "";
        String clean = s.replace("\n", " ").replace("\r", " ");
        if (clean.contains(",") || clean.contains("\"")) {
            return "\"" + clean.replace("\"", "\"\"") + "\"";
        }
        return clean;
    }

    private static double percentile(List<Integer> sorted, double p) {
        if (sorted.isEmpty()) return Double.NaN;
        double idx = p * (sorted.size() - 1);
        int lo = (int) Math.floor(idx);
        int hi = (int) Math.ceil(idx);
        if (lo == hi) return sorted.get(lo);
        double frac = idx - lo;
        return sorted.get(lo) * (1.0 - frac) + sorted.get(hi) * frac;
    }

    private static double meanInt(List<Integer> xs) {
        if (xs.isEmpty()) return Double.NaN;
        double s = 0.0;
        for (int x : xs) s += x;
        return s / xs.size();
    }

    private static String fmt(double v) {
        if (Double.isNaN(v) || Double.isInfinite(v)) return "";
        return String.format(java.util.Locale.US, "%.4f", v);
    }

    public static void main(String[] args) throws Exception {
        String mode = "audit";
        String manifestPath = null;
        String outPath = null;
        int nRandom = 10;
        int maxPlies = 200;
        long baseSeed = 20261227L;
        int nUct = 0;
        double uctSecs = 0.02;
        long perGameMs = 1500L;

        for (int i = 0; i < args.length; i++) {
            switch (args[i]) {
                case "--mode": mode = args[++i]; break;
                case "--manifest": manifestPath = args[++i]; break;
                case "--out": outPath = args[++i]; break;
                case "--n-random": nRandom = Integer.parseInt(args[++i]); break;
                case "--max-plies": maxPlies = Integer.parseInt(args[++i]); break;
                case "--seed": baseSeed = Long.parseLong(args[++i]); break;
                case "--n-uct": nUct = Integer.parseInt(args[++i]); break;
                case "--uct-secs": uctSecs = Double.parseDouble(args[++i]); break;
                case "--per-game-ms": perGameMs = Long.parseLong(args[++i]); break;
                default: break;
            }
        }
        if (manifestPath == null || outPath == null) {
            System.err.println("Usage: --mode <audit|playout> --manifest <tsv> --out <csv>");
            System.exit(2);
        }

        List<String[]> entries = new ArrayList<>();
        try (BufferedReader br = new BufferedReader(new FileReader(manifestPath))) {
            String line;
            boolean header = true;
            while ((line = br.readLine()) != null) {
                if (header) { header = false; continue; }
                if (line.trim().isEmpty()) continue;
                String[] parts = line.split("\t", -1);
                if (parts.length >= 2) entries.add(parts);
            }
        }

        try (BufferedWriter bw = new BufferedWriter(new FileWriter(outPath))) {
            if ("audit".equals(mode)) {
                bw.write("instance_id,lud_path,official_compile_ok,game_init_ok,legal_move_gen_ok,players_compiled,board_sites,init_legal_moves,is_stochastic,has_hidden_info,is_simultaneous,error_stage,error_msg\n");
                int idx = 0;
                for (String[] e : entries) {
                    idx++;
                    String id = e[0];
                    String path = e[1];
                    boolean compileOk = false, initOk = false, moveOk = false;
                    int players = -1, sites = -1, initMoves = -1;
                    String stoch = "", hidden = "", simul = "";
                    String errStage = "NONE", errMsg = "";
                    try {
                        Game g = GameLoader.loadGameFromFile(new File(path));
                        if (g == null) {
                            errStage = "COMPILE";
                            errMsg = "GameLoader returned null";
                        } else {
                            compileOk = true;
                            players = g.players().count();
                            sites = (g.board() != null) ? g.board().numSites() : -1;
                            stoch = String.valueOf(g.isStochasticGame());
                            hidden = String.valueOf(g.hiddenInformation());
                            simul = String.valueOf(g.isSimultaneousMoveGame());
                            try {
                                Trial trial = new Trial(g);
                                Context ctx = new Context(g, trial);
                                g.start(ctx);
                                initOk = true;
                                try {
                                    FastArrayList<Move> ms = g.moves(ctx).moves();
                                    initMoves = (ms != null) ? ms.size() : 0;
                                    moveOk = (initMoves > 0);
                                    if (!moveOk) {
                                        errStage = "LEGAL_MOVES";
                                        errMsg = "zero initial legal moves";
                                    }
                                } catch (Throwable t) {
                                    errStage = "LEGAL_MOVES";
                                    errMsg = t.getClass().getSimpleName() + ": " + t.getMessage();
                                }
                            } catch (Throwable t) {
                                errStage = "INIT";
                                errMsg = t.getClass().getSimpleName() + ": " + t.getMessage();
                            }
                        }
                    } catch (Throwable t) {
                        errStage = "COMPILE";
                        errMsg = t.getClass().getSimpleName() + ": " + t.getMessage();
                    }
                    bw.write(csvEscape(id) + "," + csvEscape(path) + ","
                            + compileOk + "," + initOk + "," + moveOk + ","
                            + (players >= 0 ? players : "") + ","
                            + (sites >= 0 ? sites : "") + ","
                            + (initMoves >= 0 ? initMoves : "") + ","
                            + stoch + "," + hidden + "," + simul + ","
                            + errStage + "," + csvEscape(errMsg) + "\n");
                    if (idx % 100 == 0) {
                        bw.flush();
                        System.err.println("Audited " + idx + "/" + entries.size());
                    }
                }
            } else if ("playout".equals(mode)) {
                bw.write("instance_id,lud_path,players_compiled,board_sites,n_random_req,n_random_executed,n_random_completed,n_random_censored,n_random_timed_out,budget_exhausted,random_censor_rate,bf_mean,bf_median,bf_iqr,bf_p90,bf_max,len_mean,len_median,len_iqr,draw_rate,p1_win_rate,log10_bd_rough_approx,n_uct_req,uct_completed,uct_censor_rate,uct_len_mean,uct_bf_mean,uct_p1_win_rate,uct_draw_rate,runtime_ms,error_stage,error_msg\n");
                int idx = 0;
                for (String[] e : entries) {
                    idx++;
                    String id = e[0];
                    String path = e[1];
                    long t0 = System.currentTimeMillis();
                    int players = -1, sites = -1;
                    int rComp = 0, rCens = 0, rTimedOut = 0, rDraws = 0, rP1Win = 0;
                    List<Integer> bfs = new ArrayList<>();
                    List<Integer> lens = new ArrayList<>();
                    int uComp = 0, uCens = 0, uTimedOut = 0, uDraws = 0, uP1Win = 0;
                    List<Integer> uBfs = new ArrayList<>();
                    List<Integer> uLens = new ArrayList<>();
                    String errStage = "NONE", errMsg = "";
                    try {
                        Game g = GameLoader.loadGameFromFile(new File(path));
                        if (g == null) throw new RuntimeException("GameLoader returned null");
                        players = g.players().count();
                        sites = (g.board() != null) ? g.board().numSites() : -1;

                        // Random playouts (bounded by perGameMs wall-clock budget AFTER compile)
                        // Distinguish ply-cap censoring (plies >= maxPlies) from wall-clock timeout!
                        long deadlineRandom = System.currentTimeMillis() + perGameMs;
                        for (int ep = 0; ep < nRandom; ep++) {
                            if (ep > 0 && System.currentTimeMillis() > deadlineRandom) break;
                            Random rng = new Random(baseSeed + idx * 10007L + ep * 31L);
                            Trial trial = new Trial(g);
                            Context ctx = new Context(g, trial);
                            g.start(ctx);
                            int plies = 0;
                            boolean hitTimeout = false;
                            List<Integer> epBfs = new ArrayList<>();
                            while (!ctx.trial().over() && plies < maxPlies) {
                                if (System.currentTimeMillis() > deadlineRandom) {
                                    hitTimeout = true;
                                    break;
                                }
                                FastArrayList<Move> ms = g.moves(ctx).moves();
                                if (ms == null || ms.isEmpty()) break;
                                epBfs.add(ms.size());
                                g.apply(ctx, ms.get(rng.nextInt(ms.size())));
                                plies++;
                            }
                            if (ctx.trial().over()) {
                                rComp++;
                                bfs.addAll(epBfs);
                                lens.add(plies);
                                gnu.trove.list.array.TIntArrayList ws = ctx.winners();
                                if (ws == null || ws.isEmpty() || ws.size() > 1) rDraws++;
                                else if (ws.get(0) == 1) rP1Win++;
                            } else if (hitTimeout) {
                                // Do NOT mix mid-episode wall-clock truncation into bf or ply-length stats
                                rTimedOut++;
                            } else {
                                rCens++;
                                bfs.addAll(epBfs);
                                lens.add(plies);
                            }
                        }

                        // Optional UCT playouts (bounded by perGameMs)
                        if (nUct > 0 && !g.isStochasticGame() && !g.hiddenInformation() && !g.isSimultaneousMoveGame()) {
                            long deadlineUct = System.currentTimeMillis() + perGameMs;
                            for (int ep = 0; ep < nUct; ep++) {
                                if (ep > 0 && System.currentTimeMillis() > deadlineUct) break;
                                AI ai1 = MCTS.createUCT();
                                AI ai2 = MCTS.createUCT();
                                ai1.initAI(g, 1);
                                ai2.initAI(g, 2);
                                Trial trial = new Trial(g);
                                Context ctx = new Context(g, trial);
                                g.start(ctx);
                                int plies = 0;
                                boolean hitTimeout = false;
                                List<Integer> epUBfs = new ArrayList<>();
                                while (!ctx.trial().over() && plies < maxPlies) {
                                    if (System.currentTimeMillis() > deadlineUct) {
                                        hitTimeout = true;
                                        break;
                                    }
                                    FastArrayList<Move> ms = g.moves(ctx).moves();
                                    if (ms == null || ms.isEmpty()) break;
                                    epUBfs.add(ms.size());
                                    int mover = ctx.state().mover();
                                    AI active = (mover == 1) ? ai1 : ai2;
                                    Move chosen = active.selectAction(g, new Context(ctx), uctSecs, -1, -1);
                                    if (chosen == null) chosen = ms.get(0);
                                    g.apply(ctx, chosen);
                                    plies++;
                                }
                                if (ctx.trial().over()) {
                                    uComp++;
                                    uBfs.addAll(epUBfs);
                                    uLens.add(plies);
                                    gnu.trove.list.array.TIntArrayList ws = ctx.winners();
                                    if (ws == null || ws.isEmpty() || ws.size() > 1) uDraws++;
                                    else if (ws.get(0) == 1) uP1Win++;
                                } else if (hitTimeout) {
                                    uTimedOut++;
                                } else {
                                    uCens++;
                                    uBfs.addAll(epUBfs);
                                    uLens.add(plies);
                                }
                            }
                        }
                    } catch (Throwable t) {
                        errStage = "PLAYOUT";
                        errMsg = t.getClass().getSimpleName() + ": " + t.getMessage();
                    }
                    long dt = System.currentTimeMillis() - t0;
                    Collections.sort(bfs);
                    Collections.sort(lens);
                    int rExec = rComp + rCens + rTimedOut;
                    boolean budgetExhausted = (rComp + rCens) < nRandom;
                    double bfMean = meanInt(bfs);
                    double bfMed = percentile(bfs, 0.5);
                    double bfIqr = percentile(bfs, 0.75) - percentile(bfs, 0.25);
                    double bfP90 = percentile(bfs, 0.90);
                    double bfMax = bfs.isEmpty() ? Double.NaN : bfs.get(bfs.size() - 1);
                    double lenMean = meanInt(lens);
                    double lenMed = percentile(lens, 0.5);
                    double lenIqr = percentile(lens, 0.75) - percentile(lens, 0.25);
                    double censRate = (rComp + rCens > 0) ? ((double) rCens / (rComp + rCens)) : Double.NaN;
                    double drawRate = (rComp > 0) ? ((double) rDraws / rComp) : Double.NaN;
                    double p1Rate = (rComp > 0) ? ((double) rP1Win / rComp) : Double.NaN;
                    double log10Bd = (!Double.isNaN(bfMean) && bfMean > 1.0 && !Double.isNaN(lenMean))
                            ? (lenMean * Math.log10(bfMean)) : Double.NaN;

                    double uCensRate = (uComp + uCens > 0) ? ((double) uCens / (uComp + uCens)) : Double.NaN;
                    double uLenMean = meanInt(uLens);
                    double uBfMean = meanInt(uBfs);
                    double uP1Rate = (uComp > 0) ? ((double) uP1Win / uComp) : Double.NaN;
                    double uDrawRate = (uComp > 0) ? ((double) uDraws / uComp) : Double.NaN;

                    bw.write(csvEscape(id) + "," + csvEscape(path) + ","
                            + (players >= 0 ? players : "") + "," + (sites >= 0 ? sites : "") + ","
                            + nRandom + "," + rExec + "," + rComp + "," + rCens + "," + rTimedOut + ","
                            + budgetExhausted + "," + fmt(censRate) + ","
                            + fmt(bfMean) + "," + fmt(bfMed) + "," + fmt(bfIqr) + "," + fmt(bfP90) + "," + fmt(bfMax) + ","
                            + fmt(lenMean) + "," + fmt(lenMed) + "," + fmt(lenIqr) + ","
                            + fmt(drawRate) + "," + fmt(p1Rate) + "," + fmt(log10Bd) + ","
                            + nUct + "," + uComp + "," + fmt(uCensRate) + ","
                            + fmt(uLenMean) + "," + fmt(uBfMean) + "," + fmt(uP1Rate) + "," + fmt(uDrawRate) + ","
                            + dt + "," + errStage + "," + csvEscape(errMsg) + "\n");
                    if (idx % 25 == 0) {
                        bw.flush();
                        System.err.println("Playouts " + idx + "/" + entries.size());
                    }
                }
            }
        }
    }
}
