"""
Self-updating knowledge bag for schema changes, learned mappings,
and AI-driven insights. The knowledge bag is the system's long-term memory
that improves with every pipeline run.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import yaml


def load_knowledge_bag(path: Path) -> Dict[str, Any]:
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        # Ensure all expected keys exist (backward compatibility)
        defaults = _default_knowledge_bag()
        for key, value in defaults.items():
            if key not in data:
                data[key] = value
        return data
    return _default_knowledge_bag()


def _default_knowledge_bag() -> Dict[str, Any]:
    """Return the default structure for a new knowledge bag."""
    return {
        "version": "2.0",
        "last_updated": None,
        "datasets": {},
        "schema_diffs": [],
        "learned_mappings": [],
        "level_suggestions": [],
        "imputation_overrides": [],
        "learned_format_fixes": [],
        # NEW AI-driven fields
        "ai_insights": [],          # Post-run AI reflections and supervisor insights
        "ai_quality_rules": [],     # AI-discovered validation rules
        "ai_context_briefs": [],    # Pre-run synthesized context briefs
        "run_history": [],          # Summary of each pipeline run
        "ai_generated_schemas": [], # History of AI-generated schemas
    }


def save_knowledge_bag(path: Path, knowledge_bag: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    knowledge_bag["last_updated"] = datetime.utcnow().isoformat()
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(knowledge_bag, f, sort_keys=False)


def add_learned_format_fix(
    knowledge_bag: Dict[str, Any],
    column: str,
    problem_description: str,
    fix_description: str,
    sample_before: Optional[str] = None,
    sample_after: Optional[str] = None,
) -> Dict[str, Any]:
    """Store a format fix learned by the AI (e.g. date separator ' > ' -> '-') for reuse in future runs."""
    knowledge_bag.setdefault("learned_format_fixes", [])
    knowledge_bag["learned_format_fixes"].append({
        "column": column,
        "problem": problem_description,
        "fix": fix_description,
        "sample_before": sample_before,
        "sample_after": sample_after,
        "timestamp": datetime.utcnow().isoformat(),
    })
    return knowledge_bag


def apply_learned_format_fixes(
    df: pd.DataFrame,
    learned_format_fixes: List[Dict[str, Any]],
) -> pd.DataFrame:
    """Apply learned format fixes to df (e.g. date separator ' > ' -> '-') so harmonization output is correct."""
    if df is None or df.empty or not learned_format_fixes:
        return df
    out = df.copy()
    date_like = [c for c in out.columns if any(x in c.lower() for x in ["date", "time", "dt", "period"])]
    for fix in learned_format_fixes:
        problem = (fix.get("problem") or "").lower()
        col_hint = fix.get("column") or ""
        if "separator" in problem or "date" in problem or " > " in (fix.get("fix") or ""):
            cols = [col_hint] if col_hint in out.columns else date_like
            for col in cols:
                if col not in out.columns or out[col].dtype != "object":
                    continue
                if out[col].astype(str).str.contains(" > ", regex=False, na=False).any():
                    out[col] = out[col].astype(str).str.replace(" > ", "-", regex=False)
    return out


def update_imputation_overrides(
    knowledge_bag: Dict[str, Any],
    overrides: Dict[str, str],
    source: str
) -> Dict[str, Any]:
    """Store approved imputation strategies for reuse."""
    knowledge_bag.setdefault("imputation_overrides", [])
    for column, strategy in overrides.items():
        knowledge_bag["imputation_overrides"].append({
            "column": column,
            "strategy": strategy,
            "source": source,
            "timestamp": datetime.utcnow().isoformat()
        })
    return knowledge_bag


def update_knowledge_bag(
    knowledge_bag: Dict[str, Any],
    dataset_name: str,
    profile: Dict[str, Any],
    master_schema: Dict[str, Any],
    mapping_table: Dict[str, Any],
    column_mappings: List[Dict[str, Any]],
    confidence_threshold: float
) -> Dict[str, Any]:
    knowledge_bag.setdefault("datasets", {})
    knowledge_bag["datasets"][dataset_name] = {
        "last_seen": datetime.utcnow().isoformat(),
        "shape": profile.get("shape"),
        "columns": list(profile.get("columns", {}).keys())
    }

    schema_diff = _build_schema_diff(profile, master_schema, dataset_name)
    if schema_diff:
        knowledge_bag.setdefault("schema_diffs", [])
        knowledge_bag["schema_diffs"].append(schema_diff)

    learned = _build_learned_mappings(column_mappings, dataset_name, confidence_threshold)
    if learned:
        knowledge_bag.setdefault("learned_mappings", [])
        knowledge_bag["learned_mappings"].extend(learned)

    level_suggestions = _build_level_suggestions(profile, mapping_table, dataset_name)
    if level_suggestions:
        knowledge_bag.setdefault("level_suggestions", [])
        knowledge_bag["level_suggestions"].extend(level_suggestions)

    return knowledge_bag


def _build_schema_diff(
    profile: Dict[str, Any],
    master_schema: Dict[str, Any],
    dataset_name: str
) -> Dict[str, Any]:
    source_cols = set(profile.get("columns", {}).keys())
    master_cols = {col.get("name") for col in master_schema.get("columns", [])}
    missing = sorted(master_cols - source_cols)
    extra = sorted(source_cols - master_cols)
    return {
        "dataset": dataset_name,
        "timestamp": datetime.utcnow().isoformat(),
        "missing_in_source": missing,
        "extra_in_source": extra
    }


def _build_learned_mappings(
    column_mappings: List[Dict[str, Any]],
    dataset_name: str,
    confidence_threshold: float
) -> List[Dict[str, Any]]:
    learned = []
    for mapping in column_mappings:
        learned.append({
            "dataset": dataset_name,
            "source_column": mapping.get("source_column"),
            "target_column": mapping.get("target_column"),
            "confidence": mapping.get("confidence", 0),
            "status": "auto" if mapping.get("confidence", 0) >= confidence_threshold else "review",
            "timestamp": datetime.utcnow().isoformat()
        })
    return learned


def store_ai_context_brief(
    knowledge_bag: Dict[str, Any],
    context_brief: Dict[str, Any],
    task: str = "harmonization",
) -> Dict[str, Any]:
    """Store an AI-synthesized context brief for audit trail."""
    knowledge_bag.setdefault("ai_context_briefs", [])
    knowledge_bag["ai_context_briefs"].append({
        "task": task,
        "brief": context_brief.get("context_brief", ""),
        "relevant_mappings_count": len(context_brief.get("relevant_mappings", [])),
        "known_pitfalls_count": len(context_brief.get("known_pitfalls", [])),
        "timestamp": datetime.utcnow().isoformat(),
    })
    # Keep only the last 20 briefs
    knowledge_bag["ai_context_briefs"] = knowledge_bag["ai_context_briefs"][-20:]
    return knowledge_bag


def store_run_history(
    knowledge_bag: Dict[str, Any],
    pipeline_id: str,
    input_file: str,
    quality_score: float,
    success: bool,
    issues_count: int,
    ai_assessment: str = "",
) -> Dict[str, Any]:
    """Store a pipeline run summary for trend analysis."""
    knowledge_bag.setdefault("run_history", [])
    knowledge_bag["run_history"].append({
        "pipeline_id": pipeline_id,
        "input_file": input_file,
        "quality_score": quality_score,
        "success": success,
        "issues_count": issues_count,
        "ai_assessment": ai_assessment,
        "timestamp": datetime.utcnow().isoformat(),
    })
    # Keep last 50 runs
    knowledge_bag["run_history"] = knowledge_bag["run_history"][-50:]
    return knowledge_bag


def store_ai_generated_schema(
    knowledge_bag: Dict[str, Any],
    schema: Dict[str, Any],
    source: str = "ai_generated",
) -> Dict[str, Any]:
    """Store an AI-generated schema for reference."""
    knowledge_bag.setdefault("ai_generated_schemas", [])
    knowledge_bag["ai_generated_schemas"].append({
        "source": source,
        "column_count": len(schema.get("columns", [])),
        "schema_name": schema.get("schema_name", "unknown"),
        "timestamp": datetime.utcnow().isoformat(),
    })
    # Keep last 10
    knowledge_bag["ai_generated_schemas"] = knowledge_bag["ai_generated_schemas"][-10:]
    return knowledge_bag


def get_knowledge_bag_summary(knowledge_bag: Dict[str, Any]) -> Dict[str, Any]:
    """
    Generate a compact summary of the knowledge bag for display or LLM context.
    This is a fast, non-AI summary (no API call needed).
    """
    kb = knowledge_bag or {}
    datasets = kb.get("datasets") or {}
    mappings = kb.get("learned_mappings") or []
    insights = kb.get("ai_insights") or []
    run_history = kb.get("run_history") or []

    # Compute trends
    recent_runs = run_history[-10:]
    avg_quality = (
        sum(r.get("quality_score", 0) for r in recent_runs) / len(recent_runs)
        if recent_runs else 0
    )
    success_rate = (
        sum(1 for r in recent_runs if r.get("success")) / len(recent_runs) * 100
        if recent_runs else 0
    )

    return {
        "total_datasets_seen": len(datasets),
        "total_learned_mappings": len(mappings),
        "high_confidence_mappings": sum(1 for m in mappings if (m.get("confidence") or 0) >= 0.9),
        "total_format_fixes": len(kb.get("learned_format_fixes") or []),
        "total_ai_insights": len(insights),
        "total_runs": len(run_history),
        "recent_avg_quality": round(avg_quality, 1),
        "recent_success_rate": round(success_rate, 1),
        "latest_ai_assessment": insights[-1].get("assessment", "N/A") if insights else "N/A",
        "ai_quality_rules_count": len(kb.get("ai_quality_rules") or []),
        "version": kb.get("version", "1.0"),
    }


def _build_level_suggestions(
    profile: Dict[str, Any],
    mapping_table: Dict[str, Any],
    dataset_name: str
) -> List[Dict[str, Any]]:
    suggestions: List[Dict[str, Any]] = []
    for col, details in profile.get("columns", {}).items():
        levels = details.get("levels")
        if not levels:
            continue
        known_map = mapping_table.get(col, {})
        for level in levels.keys():
            if str(level) not in known_map and level not in known_map:
                suggestions.append({
                    "dataset": dataset_name,
                    "column": col,
                    "raw_value": level,
                    "suggested_value": str(level).strip(),
                    "status": "review",
                    "timestamp": datetime.utcnow().isoformat()
                })
    return suggestions
