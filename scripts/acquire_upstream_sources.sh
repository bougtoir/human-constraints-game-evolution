#!/usr/bin/env bash
# Acquire pinned, unmodified third-party upstream sources into data/raw/ (gitignored).
# Pass --with-java-build to also compile unmodified Ludii v1.3.14 + Java evaluators (OpenJDK 17+).
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RAW_DIR="${ROOT_DIR}/data/raw"
mkdir -p "${RAW_DIR}"

DLP_COMMIT="e6080396d76e29504167c29e7f35d76fa6bbbcb3"
LUDII_TAG="v1.3.14"
LUDII_COMMIT="8ba67089dd65129c9256031f00c5a32b4618da76"
COLLINS_COMMIT="9e52b3acf1a95f81e20d2e4644b01c219557e81e"

WITH_JAVA_BUILD=0
if [ "${1:-}" = "--with-java-build" ]; then
  WITH_JAVA_BUILD=1
fi

echo "[1/3] Acquiring Digital Ludeme Project database (MIT, commit ${DLP_COMMIT})..."
python3 "${ROOT_DIR}/scripts/01_acquire_data.py"

echo "[2/3] Acquiring Ludii ${LUDII_TAG} (CC BY-NC-ND 4.0, commit ${LUDII_COMMIT}) unmodified..."
LUDII_DIR="${RAW_DIR}/ludii_v1.3.14"
if [ ! -d "${LUDII_DIR}/.git" ]; then
  git clone --depth 1 --branch "${LUDII_TAG}" https://github.com/Ludeme/Ludii.git "${LUDII_DIR}"
fi
ACTUAL_LUDII="$(git -C "${LUDII_DIR}" rev-parse HEAD)"
if [ "${ACTUAL_LUDII}" != "${LUDII_COMMIT}" ]; then
  echo "ERROR: Ludii commit mismatch: expected ${LUDII_COMMIT}, got ${ACTUAL_LUDII}" >&2
  exit 1
fi

echo "[3/3] Acquiring Collins et al. (2026) public dataset (MIT, commit ${COLLINS_COMMIT})..."
COLLINS_DIR="${RAW_DIR}/collins_intuitive_game_reasoning"
if [ ! -d "${COLLINS_DIR}/.git" ]; then
  git clone https://github.com/collinskatie/intuitive-game-reasoning.git "${COLLINS_DIR}"
fi
git -C "${COLLINS_DIR}" checkout --quiet "${COLLINS_COMMIT}"
ACTUAL_COLLINS="$(git -C "${COLLINS_DIR}" rev-parse HEAD)"
if [ "${ACTUAL_COLLINS}" != "${COLLINS_COMMIT}" ]; then
  echo "ERROR: Collins commit mismatch: expected ${COLLINS_COMMIT}, got ${ACTUAL_COLLINS}" >&2
  exit 1
fi

if [ "${WITH_JAVA_BUILD}" -eq 1 ]; then
  echo "[Optional] Building unmodified Ludii ${LUDII_TAG} + Java evaluators (OpenJDK 17+)..."
  BUILD_DIR="${RAW_DIR}/ludii_v1.3.14_build"
  mkdir -p "${BUILD_DIR}/classes"
  LIB_CP="$(find "${LUDII_DIR}" -name '*.jar' ! -name '*sources*' | sort | tr '\n' ':')"
  if [ ! -f "${BUILD_DIR}/classes/other/GameLoader.class" ]; then
    find "${LUDII_DIR}/Common/src" "${LUDII_DIR}/Language/src" "${LUDII_DIR}/Core/src" \
         "${LUDII_DIR}/Features/src" "${LUDII_DIR}/AI/src" -name '*.java' > "${BUILD_DIR}/sources.list"
    javac -parameters -J-Xmx2g -encoding UTF-8 -cp "${LIB_CP}" -d "${BUILD_DIR}/classes" @"${BUILD_DIR}/sources.list"
  fi
  javac -encoding UTF-8 -cp "${LIB_CP}${BUILD_DIR}/classes" -d "${BUILD_DIR}" \
        "${ROOT_DIR}/java/LudiiBatchEvaluator.java" "${ROOT_DIR}/java/LudiiPolicyPanelEvaluator.java"
fi

echo "Upstream source acquisition complete."
