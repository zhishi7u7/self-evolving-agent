from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


@dataclass
class Settings:
    # --- model backend ---
    base_url: str = "https://api.megaseek.dev/v1"
    api_key: str = ""
    model: str = "deepseek-v4.1-flash"
    reasoning_effort: str = "none"

    # --- concurrency / retry ---
    max_workers: int = 4
    vote: int = 3
    request_timeout: float = 120.0
    max_retries: int = 6
    rate_limit_sleep: float = 3.0

    # --- evolution ---
    max_rounds: int = 8
    patience: int = 2
    min_gain: float = 0.02
    min_gain_cases: int = 2
    regression_tolerance: int = 3
    class_recall_tolerance: float = 0.15
    macro_f1_tolerance: float = 0.02
    require_significance: bool = False
    significance_alpha: float = 0.05
    prompt_max_growth: float = 2.0
    prompt_min_limit: int = 1200
    similarity_reject: float = 0.95
    probe_count: int = 16
    probe_tolerance: int = 1
    beam_width: int = 2
    candidates_per_parent: int = 2
    canary_required_pass: float = 1.0
    canary_contract_only: bool = True
    max_error_rate: float = 0.15
    critique: bool = True
    enable_crossover: bool = True
    enable_compress: bool = True
    llm_strategy: bool = True

    # --- budget (0 = unlimited) ---
    budget_calls: int = 0
    budget_tokens: int = 0

    # --- storage ---
    cache_enabled: bool = True
    cache_dir: str = str(ROOT / ".cache" / "llm")
    runs_dir: str = str(ROOT / "runs")
    seed: int = 0

    @classmethod
    def from_env(cls) -> "Settings":
        _load_dotenv(ROOT / ".env")
        s = cls()

        def g(*names: str, default=None):
            for name in names:
                value = os.environ.get(name)
                if value not in (None, ""):
                    return value
            return default

        def gb(name: str, default: bool) -> bool:
            v = os.environ.get(name)
            if v is None or v == "":
                return default
            return v.strip().lower() not in ("0", "false", "no", "off")

        s.base_url = g("MEGASEEK_BASE_URL", "EVOLVE_BASE_URL", "OPENAI_BASE_URL", default=s.base_url) or s.base_url
        s.api_key = g("MEGASEEK_API_KEY", "EVOLVE_API_KEY", "OPENAI_API_KEY", default="") or ""
        s.model = g("MEGASEEK_MODEL", "EVOLVE_MODEL", "OPENAI_MODEL", default=s.model) or s.model
        s.reasoning_effort = g("EVOLVE_REASONING_EFFORT", default=s.reasoning_effort) or s.reasoning_effort
        s.max_workers = int(g("EVOLVE_MAX_WORKERS", default=s.max_workers))
        s.vote = int(g("EVOLVE_VOTE", default=s.vote))
        s.request_timeout = float(g("EVOLVE_TIMEOUT", default=s.request_timeout))
        s.max_retries = int(g("EVOLVE_MAX_RETRIES", default=s.max_retries))
        s.rate_limit_sleep = float(g("EVOLVE_RATE_LIMIT_SLEEP", default=s.rate_limit_sleep))
        s.max_rounds = int(g("EVOLVE_MAX_ROUNDS", default=s.max_rounds))
        s.patience = int(g("EVOLVE_PATIENCE", default=s.patience))
        s.min_gain = float(g("EVOLVE_MIN_GAIN", default=s.min_gain))
        s.min_gain_cases = int(g("EVOLVE_MIN_GAIN_CASES", default=s.min_gain_cases))
        s.regression_tolerance = int(g("EVOLVE_REGRESSION_TOLERANCE", default=s.regression_tolerance))
        s.class_recall_tolerance = float(g("EVOLVE_CLASS_RECALL_TOLERANCE", default=s.class_recall_tolerance))
        s.macro_f1_tolerance = float(g("EVOLVE_MACRO_F1_TOLERANCE", default=s.macro_f1_tolerance))
        s.require_significance = gb("EVOLVE_REQUIRE_SIGNIFICANCE", s.require_significance)
        s.significance_alpha = float(g("EVOLVE_SIGNIFICANCE_ALPHA", default=s.significance_alpha))
        s.prompt_max_growth = float(g("EVOLVE_PROMPT_MAX_GROWTH", default=s.prompt_max_growth))
        s.prompt_min_limit = int(g("EVOLVE_PROMPT_MIN_LIMIT", default=s.prompt_min_limit))
        s.similarity_reject = float(g("EVOLVE_SIMILARITY_REJECT", default=s.similarity_reject))
        s.probe_count = int(g("EVOLVE_PROBE_COUNT", default=s.probe_count))
        s.probe_tolerance = int(g("EVOLVE_PROBE_TOLERANCE", default=s.probe_tolerance))
        s.beam_width = int(g("EVOLVE_BEAM_WIDTH", default=s.beam_width))
        s.candidates_per_parent = int(g("EVOLVE_CANDIDATES", default=s.candidates_per_parent))
        s.canary_required_pass = float(g("EVOLVE_CANARY_REQUIRED_PASS", default=s.canary_required_pass))
        s.canary_contract_only = gb("EVOLVE_CANARY_CONTRACT_ONLY", s.canary_contract_only)
        s.max_error_rate = float(g("EVOLVE_MAX_ERROR_RATE", default=s.max_error_rate))
        s.critique = gb("EVOLVE_CRITIQUE", s.critique)
        s.enable_crossover = gb("EVOLVE_CROSSOVER", s.enable_crossover)
        s.enable_compress = gb("EVOLVE_COMPRESS", s.enable_compress)
        s.llm_strategy = gb("EVOLVE_LLM_STRATEGY", s.llm_strategy)
        s.budget_calls = int(g("EVOLVE_BUDGET_CALLS", default=s.budget_calls))
        s.budget_tokens = int(g("EVOLVE_BUDGET_TOKENS", default=s.budget_tokens))
        s.cache_enabled = gb("EVOLVE_CACHE", s.cache_enabled)
        s.cache_dir = g("EVOLVE_CACHE_DIR", default=s.cache_dir) or s.cache_dir
        s.runs_dir = g("EVOLVE_RUNS_DIR", default=s.runs_dir) or s.runs_dir
        s.seed = int(g("EVOLVE_SEED", default=s.seed))
        return s

    def require_api_key(self) -> str:
        if not self.api_key:
            raise RuntimeError(
                "未配置 API key：请设置 MEGASEEK_API_KEY（或 EVOLVE_API_KEY / OPENAI_API_KEY），"
                "或复制 .env.example 为项目根目录 .env 并填入真实值（.env 不要提交到仓库）。"
            )
        return self.api_key

    def snapshot(self) -> dict:
        data = asdict(self)
        data["api_key"] = "***" if self.api_key else ""
        return data
