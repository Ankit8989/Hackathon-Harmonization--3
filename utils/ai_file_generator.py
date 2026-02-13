"""
AI-Driven Supporting File Generator.

Uses LLM + knowledge bag to generate:
- Master schemas
- Mapping tables
- Validation rules
- Data dictionaries

All generation is context-aware: the AI considers the knowledge bag
(patterns from previous runs) to produce more accurate outputs.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import yaml

from agents.llm_reasoning_agent import get_llm_reasoning_agent
from config import METADATA_DIR
from utils.knowledge_bag import (
    load_knowledge_bag,
    save_knowledge_bag,
    store_ai_generated_schema,
)


def _summarize_df_for_ai(df: pd.DataFrame) -> Dict[str, Any]:
    """Build compact statistics from DataFrame for LLM consumption (no raw rows)."""
    if df is None or df.empty:
        return {"error": "empty dataframe"}

    summary: Dict[str, Any] = {
        "total_rows": int(len(df)),
        "total_columns": int(len(df.columns)),
        "columns": {},
    }

    for col in df.columns:
        series = df[col]
        if isinstance(series, pd.DataFrame):
            if series.shape[1] == 0:
                continue
            series = series.iloc[:, 0]

        col_info: Dict[str, Any] = {
            "dtype": str(series.dtype),
            "non_null_count": int(series.notna().sum()),
            "null_count": int(series.isna().sum()),
            "null_percentage": round(float(series.isna().mean() * 100), 2) if len(series) > 0 else 0.0,
            "unique_count": int(series.nunique()),
        }

        if pd.api.types.is_numeric_dtype(series):
            numeric = pd.to_numeric(series, errors="coerce")
            if numeric.notna().any():
                col_info["min"] = float(numeric.min())
                col_info["max"] = float(numeric.max())
                col_info["mean"] = round(float(numeric.mean()), 2)
                col_info["std"] = round(float(numeric.std()), 2) if numeric.notna().sum() > 1 else 0

        # Top value frequencies
        value_counts = series.value_counts(dropna=True).head(8).to_dict()
        col_info["top_values"] = {str(k): int(v) for k, v in value_counts.items()}

        summary["columns"][str(col)] = col_info

    return summary


def ai_generate_master_schema(
    df: pd.DataFrame,
    existing_schema: Optional[Dict[str, Any]] = None,
    knowledge_bag_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Use AI + knowledge bag to generate a comprehensive master schema
    from raw data statistics.

    Returns:
        Generated schema dict (YAML-ready)
    """
    kb_path = knowledge_bag_path or (METADATA_DIR / "knowledge_bag.yaml")
    knowledge_bag = load_knowledge_bag(kb_path)
    data_stats = _summarize_df_for_ai(df)

    llm_agent = get_llm_reasoning_agent()
    schema, tokens = llm_agent.ai_generate_master_schema(
        data_stats=data_stats,
        knowledge_context=knowledge_bag,
        existing_schema=existing_schema,
    )

    # Store in knowledge bag for future reference
    store_ai_generated_schema(knowledge_bag, schema, source="ai_generate_master_schema")
    save_knowledge_bag(kb_path, knowledge_bag)

    return schema


def ai_generate_mapping_table(
    df: pd.DataFrame,
    existing_mappings: Optional[Dict[str, Any]] = None,
    knowledge_bag_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Use AI + knowledge bag to generate value mapping tables
    from raw data value distributions.

    Returns:
        Generated mapping tables dict (YAML-ready)
    """
    kb_path = knowledge_bag_path or (METADATA_DIR / "knowledge_bag.yaml")
    knowledge_bag = load_knowledge_bag(kb_path)
    data_stats = _summarize_df_for_ai(df)

    llm_agent = get_llm_reasoning_agent()
    mappings, tokens = llm_agent.ai_generate_mapping_table(
        data_stats=data_stats,
        knowledge_context=knowledge_bag,
        existing_mappings=existing_mappings,
    )

    return mappings


def ai_generate_validation_rules(
    df: pd.DataFrame,
    existing_rules: Optional[List[Dict[str, Any]]] = None,
    knowledge_bag_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Use AI + knowledge bag to generate validation rules
    from raw data statistics.

    Returns:
        Generated validation rules dict (YAML-ready)
    """
    kb_path = knowledge_bag_path or (METADATA_DIR / "knowledge_bag.yaml")
    knowledge_bag = load_knowledge_bag(kb_path)
    data_stats = _summarize_df_for_ai(df)

    llm_agent = get_llm_reasoning_agent()
    rules, tokens = llm_agent.ai_generate_validation_rules(
        data_stats=data_stats,
        knowledge_context=knowledge_bag,
        existing_rules=existing_rules,
    )

    return rules


def ai_generate_all_supporting_files(
    df: pd.DataFrame,
    output_dir: Optional[Path] = None,
    knowledge_bag_path: Optional[Path] = None,
) -> Dict[str, Path]:
    """
    Generate ALL supporting files (master schema, mapping tables, validation rules)
    using AI + knowledge bag in one shot.

    Returns:
        Dict of file type -> output path
    """
    out_dir = output_dir or METADATA_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    generated_files: Dict[str, Path] = {}

    # 1. AI-generated Master Schema
    schema = ai_generate_master_schema(df, knowledge_bag_path=knowledge_bag_path)
    schema_path = out_dir / "ai_master_metadata.yaml"
    with open(schema_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(schema, f, sort_keys=False, allow_unicode=True)
    generated_files["master_schema"] = schema_path

    # 2. AI-generated Mapping Tables
    mappings = ai_generate_mapping_table(df, knowledge_bag_path=knowledge_bag_path)
    mapping_path = out_dir / "ai_mapping_table.yaml"
    # Extract just the mapping_tables key if present
    mapping_data = mappings.get("mapping_tables", mappings)
    with open(mapping_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(mapping_data, f, sort_keys=False, allow_unicode=True)
    generated_files["mapping_table"] = mapping_path

    # 3. AI-generated Validation Rules
    rules = ai_generate_validation_rules(df, knowledge_bag_path=knowledge_bag_path)
    rules_path = out_dir / "ai_validation_rules.yaml"
    with open(rules_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(rules, f, sort_keys=False, allow_unicode=True)
    generated_files["validation_rules"] = rules_path

    return generated_files


def ai_narrate_data_profile(
    df: pd.DataFrame,
    knowledge_bag_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Generate a natural language data profile narrative using AI.

    Returns:
        Dict with narrative_profile, key_characteristics, data_story, etc.
    """
    kb_path = knowledge_bag_path or (METADATA_DIR / "knowledge_bag.yaml")
    knowledge_bag = load_knowledge_bag(kb_path)
    data_stats = _summarize_df_for_ai(df)

    llm_agent = get_llm_reasoning_agent()
    narrative, tokens = llm_agent.ai_narrate_data_profile(
        data_stats=data_stats,
        knowledge_context=knowledge_bag,
    )

    return narrative
