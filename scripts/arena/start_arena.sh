#!/usr/bin/env bash
# Arena App 客户端开跑器（面向 AppImage 桌面版，不依赖手工搭工作区）。
#
# App 本身就是 host：它启动本地服务（默认 127.0.0.1:<port>），在
# ~/.config/Arena-1/workspaces/<名字>/ 下生成受保护工作区，并给每个工作区一个
# 开发计时会话（创建时即开始，且不可重置）。
#
# 用法：
#   bash scripts/arena/start_arena.sh list                 # 列出所有工作区与剩余时间
#   bash scripts/arena/start_arena.sh install   [WS]       # 只把 strategy.py 写进去
#   bash scripts/arena/start_arena.sh preflight [WS]       # 契约/体积/计时自检
#   bash scripts/arena/start_arena.sh smoke     [WS]       # 30 s × 1 局
#   bash scripts/arena/start_arena.sh full      [WS]       # 420 s × 5 局换边
#   bash scripts/arena/start_arena.sh submit    [WS]       # 交当前 strategy.py
#
# WS 省略时自动取最近修改的那个工作区；也可用 ARENA_WS 指定。
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
APP_HOME="${ARENA_HOME:-$HOME/.config/Arena-1}"
WS_ROOT="$APP_HOME/workspaces"
PY="${ARENA_PY:-python3}"
SRC_STRATEGY="$ROOT/arena_ref/strategy.py"
SRC_SHOWCASE="$ROOT/arena_ref/showcase.json"
SOURCE_LIMIT=$((512*1024))
SHOWCASE_LIMIT=$((64*1024))

MODE="${1:-list}"
WS="${2:-${ARENA_WS:-}}"
[[ -z "$WS" && -d "$WS_ROOT" ]] && WS="$(ls -dt "$WS_ROOT"/*/ 2>/dev/null | head -1)"
WS="${WS%/}"

say() { printf '\n\033[1m== %s ==\033[0m\n' "$*"; }
die() { printf '\033[31m[FAIL]\033[0m %s\n' "$*" >&2; exit 1; }
ok()  { printf '\033[32m[ ok ]\033[0m %s\n' "$*"; }
warn(){ printf '\033[33m[warn]\033[0m %s\n' "$*"; }

# 读 agent.json 里的计时会话 → 一行摘要；过期返回 1
clock_line() {
  "$PY" - "$1" <<'PY'
import json, sys, time, datetime
p = sys.argv[1] + "/agent.json"
try:
    t = json.load(open(p, encoding="utf-8"))["training"]
except Exception as e:
    print("agent.json 不可读：%s" % e); sys.exit(2)
def ts(v): return datetime.datetime.fromtimestamp(v).strftime("%m-%d %H:%M:%S")
if t.get("started_at") is None:
    print("未开始 · 限额 %d 分钟 · session %s" % (t["time_limit_seconds"] // 60, t["session_id"]))
    sys.exit(3)
rem = t["deadline_at"] - time.time()
state = "已结束" if rem <= 0 else "进行中，剩余 %d 分 %02d 秒" % (rem // 60, rem % 60)
print("%s · 限额 %d 分钟 · 起 %s → 止 %s · session %s"
      % (state, t["time_limit_seconds"] // 60, ts(t["started_at"]), ts(t["deadline_at"]), t["session_id"]))
sys.exit(0 if rem > 0 else 1)
PY
}

case "$MODE" in
  list)
    say "Arena 工作区（$WS_ROOT）"
    [[ -d "$WS_ROOT" ]] || die "没有工作区目录：$WS_ROOT（先在 App 里创建工作区）"
    for d in "$WS_ROOT"/*/; do
      d="${d%/}"
      printf '  %-40s ' "$(basename "$d")"
      clock_line "$d" || true
    done
    echo
    echo "计时在 App 创建工作区时立即开始且不可重置：过期的目录只能弃用，需新开一个。"
    exit 0
    ;;

  install|preflight|smoke|full|submit) ;;
  *) die "未知阶段：$MODE（list|install|preflight|smoke|full|submit）" ;;
esac

[[ -d "$WS" ]] || die "工作区不存在：'$WS'（用 list 看可用工作区，或传第二个参数）"
mkdir -p "$WS/practice/logs" 2>/dev/null

# ---------------------------------------------------------------- install
if [[ "$MODE" == install || ! -f "$WS/strategy.py" ]]; then
  say "写入 strategy.py"
  [[ -f "$SRC_STRATEGY" ]] || die "缺少交付件 $SRC_STRATEGY"
  cp -f "$SRC_STRATEGY" "$WS/strategy.py"
  ok "strategy.py → $(printf '%s' "$WS") ($(wc -c <"$WS/strategy.py" | awk '{printf "%.1f KiB", $1/1024}'))"
  if [[ -f "$SRC_SHOWCASE" ]]; then
    cp -f "$SRC_SHOWCASE" "$WS/showcase.json"
    ok "showcase.json → $(wc -c <"$WS/showcase.json" | awk '{printf "%.1f KiB", $1/1024}')（上限 64 KiB）"
  fi
  [[ "$MODE" == install ]] && { echo; echo "下一步：bash $0 preflight \"$WS\""; exit 0; }
fi

# ---------------------------------------------------------------- preflight
say "计时会话"
clock_line "$WS"; rc=$?
case $rc in
  1) die "本工作区计时已结束，且 started_at 写入后不可重置 —— 请在 App 里新建一个工作区再跑";;
  3) warn "计时尚未开始；App 创建工作区时会自动开始，命令行 arena.py 在开始前会拒绝练习";;
  2) warn "agent.json 无法解析";;
  *) ;;
esac

say "受保护文件（hash 锁定，改一个字节就会被拒）"
for f in arena.py sdk.py arena.json agent.json AGENT_GUIDE.md SHOWCASE.md; do
  [[ -f "$WS/$f" ]] && ok "$f" || die "缺 $f —— 工作区不完整，请用 App 重建"
done

say "工作区文件白名单（只允许 strategy.py + showcase.json + practice/）"
rm -rf "$WS/__pycache__"   # 上一次运行可能残留
extra=$(cd "$WS" && ls -A | grep -vxE 'arena\.py|sdk\.py|arena\.json|agent\.json|AGENT_GUIDE\.md|AGENT_GUIDE\.en\.md|AGENT_TASK\.md|SHOWCASE\.md|strategy\.py|showcase\.json|practice' || true)
if [[ -n "$extra" ]]; then
  warn "多出这些文件会导致 test/submit 被拒："; printf '     %s\n' $extra
  printf '     处理：mv 到 practice/ 下\n'
else
  ok "无多余文件"
fi

say "体积"
sz=$(wc -c <"$WS/strategy.py"); ok "strategy.py = $sz B / $SOURCE_LIMIT"
(( sz <= SOURCE_LIMIT )) || die "超过 512 KiB（worker.SOURCE_LIMIT）"
if [[ -f "$WS/showcase.json" ]]; then
  csz=$(wc -c <"$WS/showcase.json"); ok "showcase.json = $csz B / $SHOWCASE_LIMIT"
  (( csz <= SHOWCASE_LIMIT )) || die "showcase.json 超过 64 KiB"
else
  warn "没有 showcase.json：策略库不展示、网页上传会被要求补"
fi

say "自包含性（-S，等价比赛容器：只有标准库 + sdk.py，Python 3.12，无网络）"
( cd "$WS" && "$PY" -S -B -c '
import ast, sys
src = open("strategy.py", encoding="utf-8").read()
ast.parse(src)
bad = [m for m in ("torch","numpy","threading","multiprocessing","subprocess","socket","requests")
       if ("import "+m) in src or ("from "+m) in src]
if bad: sys.exit("banned imports: " + ",".join(bad))
import sdk, strategy
assert callable(strategy.act)
print("AST ok; sdk import ok; act() callable")
' ) && ok "单文件自包含" || die "自包含检查失败"

# ---------------------------------------------------------------- run
run_cli() {
  local label="$1"; shift
  local log="$WS/practice/logs/$(date +%Y%m%d-%H%M%S)-$label.log"
  say "python3 -B arena.py $*"
  ( cd "$WS" && "$PY" -B arena.py "$@" 2>&1 | tee "$log" )
  echo "--- 日志：$log"
}

case "$MODE" in
  preflight)
    run_cli status status
    echo
    echo "预检通过。正式开跑："
    echo "  bash $0 smoke \"$WS\"    # 30 s × 1 局，先确认容器里不炸"
    echo "  bash $0 full  \"$WS\"    # 420 s × 5 局换边"
    ;;

  smoke)
    run_cli status status
    run_cli smoke test --opponent baseline --duration 30 --games 1 --seed 42
    echo
    echo "结果：cd \"$WS\" && $PY -B arena.py results <JOB_ID>"
    echo "先看 policy_errors 是否 0；非 0 表示走了异常回退，diagnostics 会带 traceback。"
    ;;

  full)
    run_cli status status
    run_cli full test --opponent baseline --duration 420 --games 5 --seed 100 --swap-sides
    echo
    echo "结果：cd \"$WS\" && $PY -B arena.py results <JOB_ID>"
    ;;

  submit)
    run_cli status status
    run_cli submit submit
    echo
    echo "再跑一次 status 确认 versions 里出现新版本号。"
    ;;
esac
