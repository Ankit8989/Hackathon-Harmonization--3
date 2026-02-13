"""
LLM Reasoning Agent for the Agentic AI Data Harmonization System.
Provides shared LLM-based reasoning capabilities for all agents.
"""

import json
import re
from typing import Any, Dict, List, Optional, Tuple

from agents.base_agent import BaseAgent
from config import AZURE_CONFIG
from models.schemas import AgentResponse, ProcessingStatus


class LLMReasoningAgent(BaseAgent):
    """
    Shared LLM reasoning utility agent.
    
    Provides common LLM-based analysis capabilities:
    - Column mapping inference
    - Anomaly explanation
    - Ambiguity resolution
    - Data quality analysis
    - Schema inference
    """
    
    PROMPT_TEMPLATES = {
        "column_mapping": """You are a data engineering expert analyzing column mappings between a source dataset and a master schema.

TASK: Analyze the following columns and determine the best mappings.

SOURCE COLUMNS:
{source_columns}

MASTER SCHEMA COLUMNS:
{master_columns}

For each source column, determine:
1. The most likely matching master column (or "UNMAPPED" if no match)
2. Confidence score (0.0 to 1.0)
3. Reasoning for the mapping
4. Any transformation needed

RESPOND IN STRICT JSON FORMAT:
{{
    "mappings": [
        {{
            "source_column": "source_col_name",
            "target_column": "target_col_name or UNMAPPED",
            "confidence": 0.95,
            "reasoning": "explanation",
            "transformation": "description of transformation needed or null"
        }}
    ],
    "unmapped_source": ["list of source columns with no match"],
    "missing_required": ["list of required master columns not found in source"],
    "overall_confidence": 0.85,
    "analysis_summary": "overall analysis"
}}""",

        "anomaly_explanation": """You are a data quality expert analyzing anomalies in a dataset.

TASK: Analyze the following data anomalies and provide explanations.

COLUMN: {column_name}
DATA TYPE: {data_type}
EXPECTED RANGE: {expected_range}

ANOMALIES DETECTED:
{anomalies}

SAMPLE VALUES:
{sample_values}

For each anomaly type, provide:
1. Likely root cause
2. Business impact assessment
3. Recommended action (fix, flag, or ignore)
4. Confidence in the assessment

RESPOND IN STRICT JSON FORMAT:
{{
    "anomaly_analysis": [
        {{
            "anomaly_type": "type of anomaly",
            "root_cause": "likely cause",
            "business_impact": "impact description",
            "recommended_action": "fix|flag|ignore",
            "fix_suggestion": "how to fix if applicable",
            "confidence": 0.85
        }}
    ],
    "overall_severity": "blocking|fixable|ignorable",
    "summary": "overall analysis summary"
}}""",

        "ambiguity_resolution": """You are a data harmonization expert resolving ambiguous data mappings.

TASK: Resolve the following ambiguous mapping situation.

SOURCE COLUMN: {source_column}
SAMPLE VALUES: {sample_values}

CANDIDATE TARGETS:
{candidate_targets}

CONTEXT:
{context}

Determine the best target mapping considering:
1. Semantic similarity
2. Data type compatibility
3. Value patterns
4. Business context

RESPOND IN STRICT JSON FORMAT:
{{
    "selected_target": "best_target_column",
    "confidence": 0.85,
    "reasoning": "detailed explanation",
    "alternative_targets": [
        {{
            "target": "alternative_column",
            "confidence": 0.65,
            "why_not_selected": "reason"
        }}
    ],
    "transformation_needed": "description or null",
    "warnings": ["any warnings about this mapping"]
}}""",

        "data_quality_analysis": """You are a data quality analyst reviewing a dataset summary.

TASK: Analyze the following data quality metrics and provide recommendations.

DATASET SUMMARY:
{dataset_summary}

COLUMN STATISTICS:
{column_statistics}

BUSINESS RULES:
{business_rules}

Analyze:
1. Overall data quality assessment
2. Critical issues that block processing
3. Issues that can be auto-fixed
4. Issues that can be safely ignored
5. Recommendations for improvement

RESPOND IN STRICT JSON FORMAT:
{{
    "overall_quality_score": 85.5,
    "is_acceptable": true,
    "critical_issues": [
        {{
            "issue": "description",
            "column": "column_name",
            "severity": "blocking",
            "recommendation": "what to do"
        }}
    ],
    "fixable_issues": [...],
    "ignorable_issues": [...],
    "recommendations": ["list of recommendations"],
    "summary": "overall summary"
}}""",

        "schema_inference": """You are a data architect inferring schema information from data samples.

TASK: Analyze the following data samples and infer the schema.

COLUMN: {column_name}
SAMPLE VALUES: {sample_values}
VALUE COUNTS: {value_counts}

Determine:
1. Most likely data type
2. Whether it's categorical or continuous
3. Probable constraints (min, max, allowed values)
4. Suggested canonical name
5. Any data quality concerns

RESPOND IN STRICT JSON FORMAT:
{{
    "inferred_type": "string|integer|float|boolean|datetime|categorical",
    "is_categorical": true,
    "suggested_canonical_name": "snake_case_name",
    "constraints": {{
        "min_value": null,
        "max_value": null,
        "allowed_values": ["list"] or null,
        "pattern": "regex pattern or null"
    }},
    "quality_concerns": ["list of concerns"],
    "confidence": 0.90,
    "reasoning": "explanation"
}}""",

        "transformation_suggestion": """You are a data transformation expert.

TASK: Suggest transformations to convert source data to target format.

SOURCE COLUMN: {source_column}
SOURCE TYPE: {source_type}
SOURCE SAMPLES: {source_samples}

TARGET COLUMN: {target_column}
TARGET TYPE: {target_type}
TARGET CONSTRAINTS: {target_constraints}

Provide transformation logic that:
1. Converts data types appropriately
2. Handles edge cases
3. Preserves data integrity
4. Handles null/missing values

RESPOND IN STRICT JSON FORMAT:
{{
    "transformation_type": "scale_normalize|value_map|type_cast|date_format|custom",
    "transformation_logic": "description of transformation",
    "python_expression": "pandas expression to apply",
    "handles_nulls": true,
        "potential_data_loss": false,
        "confidence": 0.90,
        "warnings": ["any warnings"]
    }}""",

        "agentic_code_improvement": """You are an autonomous data engineer inside an agentic data-cleaning loop.

You NEVER see raw data. You only see:
- Per-column statistics (null %, min, max, mean, top values)
- Overall data-quality summary
- Optional error message from the last code you generated
- Optional learned fixes from previous runs

Your job is to:
- Generate SAFE Python code that operates on a pandas DataFrame named df
- Actually CHANGE df to improve missing-value handling, format issues, and obvious data-quality problems
- Avoid file I/O, network calls, or imports (pd and np are already available)

YOU MUST:
- Always modify df in a meaningful way (no-op code is not allowed)
- Look at "top_values" for each column: if you see date-like values with WRONG separators (e.g. "2024 > 06 > 01" using " > " instead of "-"), fix them to standard format. For survey/data dates use hyphen: YYYY-MM-DD. Example: df["survey_date"] = df["survey_date"].astype(str).str.replace(" > ", "-", regex=False) then parse with pd.to_datetime(..., errors="coerce") and format back to "%Y-%m-%d".
- Fix other format issues (typos, inconsistent casing, wrong delimiters) when evident from top_values.
- Prioritize the top 3–5 columns with the highest null percentage for imputation
- For numeric columns with missing values, use mean/median imputation
- For categorical/string columns with missing values, use a constant like "Unknown"
- Keep transformations simple and explainable

LEARNED FROM PREVIOUS RUNS (use to improve this run):
{learned_format_fixes}

Current iteration: {iteration}

DATAFRAME STATS (before this iteration):
{stats_before}

DATA QUALITY SUMMARY (before this iteration):
{dq_before}

LAST ERROR (if any, may be empty):
{last_error}

RULES:
- Only modify the existing DataFrame df
- Do NOT read or write any files
- Do NOT import any new libraries
- Focus on:
  - fixing date/format issues (wrong separators like " > " in dates -> use "-", then standard YYYY-MM-DD)
  - filling or safely handling missing values
  - fixing obviously invalid numeric ranges (e.g. negative ages)
  - lightweight transformations that are reversible

RESPOND IN STRICT JSON (no comments, no extra keys) with this shape:
{{
  "code": "Python code that assumes df, pd, np exist. Either modify df in-place or assign df = <new_df>.",
  "description": "Short summary of what the code does.",
  "expected_effect": "What quality issues this should improve.",
  "confidence": 0.9
}}""",

        "schema_validation_from_knowledge": """You are a data engineer doing schema validation. You have LEARNED from previous runs (knowledge bag) and see CURRENT data stats. Your job is to suggest column mappings (source → master) and validation issues.

LEARNED FROM PREVIOUS RUNS (knowledge bag):
{knowledge_bag_summary}

MASTER SCHEMA (target columns):
{master_schema_summary}

CURRENT DATA STATS (this file; no raw rows):
{current_stats}

TASK:
1. Suggest column mappings: for each column in current data, map to the best matching master column (or UNMAPPED).
2. Use knowledge bag (learned_mappings, schema_diffs, datasets) to prefer mappings we have seen before.
3. List any validation_errors (blocking) and validation_warnings (fixable).
4. Be concise; confidence 0.0-1.0 per mapping.

RESPOND IN STRICT JSON ONLY (no markdown, no explanation):
{{
  "mappings": [
    {{ "source_column": "name_in_current_data", "target_column": "master_column_or_UNMAPPED", "confidence": 0.95, "reasoning": "brief reason" }}
  ],
  "validation_errors": ["blocking issue 1", "..."],
  "validation_warnings": ["fixable warning 1", "..."],
  "analysis_summary": "1-2 sentences"
}}""",

        "suggest_harmonization_options": """You are a data engineer. Given what we LEARNED from previous runs (knowledge bag) and CURRENT data stats, suggest harmonization options. No raw rows.

LEARNED FROM PREVIOUS RUNS:
{knowledge_bag_summary}

CURRENT DATA STATS (columns, null %, types, top_values):
{current_stats}

TASK: Suggest options for harmonization. Prefer learned imputation_overrides when present.
- column_strategies: for each column with missing values, suggest one of: Replace with MEAN, Replace with MEDIAN, Replace with 0, Replace with MODE, Replace with 'Unknown', Replace with 'Other', Keep missing, Remove rows, Drop column.
- standardize_cols: true/false (normalize column names)
- remove_special: true/false (clean special chars in values)
- date_standardize: true/false (normalize date columns to YYYY-MM-DD)
- country_mapping: true/false (standardize country to codes)
- category_mapping: true/false (standardize channel/type values)
- default_numeric: "Replace with MEAN" or "Replace with MEDIAN" or "Replace with 0"
- default_text: "Replace with 'Unknown'" or "Replace with 'Other'"

RESPOND IN STRICT JSON ONLY:
{{
  "column_strategies": {{ "column_name": "Replace with MEAN" or "Replace with 'Unknown'" etc }},
  "standardize_cols": true,
  "remove_special": true,
  "date_standardize": true,
  "country_mapping": true,
  "category_mapping": true,
  "default_numeric": "Replace with MEAN",
  "default_text": "Replace with 'Unknown'"
}}""",

        # =====================================================================
        # NEW AI-POWERED CAPABILITIES
        # =====================================================================

        "ai_supervisor_decision": """You are a senior data pipeline supervisor with access to historical knowledge from previous harmonization runs.

TASK: Make an intelligent go/no-go decision for the current pipeline stage.

PIPELINE STAGE: {stage}
CONFIDENCE SCORE: {confidence}

AGENT RESULT SUMMARY:
{agent_result_summary}

KNOWLEDGE FROM PREVIOUS RUNS:
{knowledge_context}

HISTORICAL PATTERNS:
- Datasets processed before: {datasets_seen}
- Common issues seen: {common_issues}
- Average quality scores: {avg_quality}

CURRENT ISSUES:
{current_issues}

Based on your experience with similar datasets and the knowledge bag:
1. Should we PROCEED, RETRY (with adjusted parameters), or ABORT?
2. If similar datasets succeeded before, what made them succeed?
3. What specific risks exist for THIS dataset based on patterns?
4. What parameters should be adjusted if retrying?

RESPOND IN STRICT JSON:
{{
    "decision": "proceed|retry|abort|request_review",
    "reasoning": "detailed explanation referencing historical patterns and current state",
    "confidence": 0.85,
    "risk_level": "low|medium|high",
    "similar_datasets": ["names of similar datasets from history"],
    "retry_suggestions": {{
        "agent": "agent to retry or null",
        "parameter_adjustments": {{}},
        "expected_improvement": "what retrying would fix"
    }},
    "conditions": ["conditions for proceeding"],
    "recommendations": ["actionable recommendations"],
    "knowledge_bag_update": "any new insight to store in knowledge bag for future runs"
}}""",

        "ai_reflect_on_run": """You are an AI data engineering expert reflecting on a completed data harmonization pipeline run.

TASK: Analyze what happened during this run and extract learnings for future runs.

PIPELINE SUMMARY:
{pipeline_summary}

STAGES COMPLETED:
{stages_summary}

QUALITY SCORES:
- Structural validation confidence: {sv_confidence}
- Data quality score: {dq_score}
- Harmonization confidence: {harm_confidence}
- Final pipeline confidence: {final_confidence}

ISSUES ENCOUNTERED:
{issues_encountered}

TRANSFORMATIONS APPLIED:
{transformations_applied}

KNOWLEDGE BAG (what we knew before this run):
{knowledge_before}

Reflect on this run and provide:
1. What went well and why
2. What could be improved and how
3. NEW PATTERNS to remember for future datasets
4. Column mapping insights that should be saved
5. Data quality patterns that are reusable
6. Recommended updates to the knowledge bag

RESPOND IN STRICT JSON:
{{
    "run_assessment": "excellent|good|acceptable|poor",
    "what_went_well": ["list of positive outcomes with reasons"],
    "what_could_improve": ["list of improvements with specific suggestions"],
    "new_patterns_learned": [
        {{
            "pattern_type": "column_mapping|data_quality|transformation|schema",
            "description": "what was learned",
            "applicable_to": "what future datasets this applies to",
            "confidence": 0.9
        }}
    ],
    "knowledge_bag_updates": {{
        "new_mappings_to_remember": [
            {{"source": "col_name", "target": "canonical_name", "context": "when to use this mapping"}}
        ],
        "new_quality_rules": ["rules to add for future validation"],
        "new_format_patterns": ["format patterns detected"],
        "schema_evolution_notes": "how the schema is evolving across runs"
    }},
    "recommendations_for_next_run": ["ordered list of recommendations"],
    "summary": "2-3 sentence summary of this reflection"
}}""",

        "ai_generate_master_schema": """You are a senior data architect. Given raw data statistics and optionally a knowledge bag from prior runs, generate a comprehensive master schema.

RAW DATA STATISTICS (no raw rows, only aggregates):
{data_stats}

KNOWLEDGE FROM PREVIOUS RUNS (if any):
{knowledge_context}

EXISTING SCHEMA (if upgrading, otherwise empty):
{existing_schema}

TASK: Generate a complete master schema definition that:
1. Defines canonical column names (snake_case, descriptive)
2. Infers correct data types from value distributions
3. Sets appropriate validation rules (min/max, patterns, required)
4. Suggests aliases based on common naming variations
5. Marks key columns and required fields
6. Adds business rule constraints
7. Uses knowledge bag patterns to improve accuracy

RESPOND IN STRICT JSON:
{{
    "schema_name": "auto_generated_schema",
    "version": "1.0.0",
    "description": "AI-generated master schema based on data analysis",
    "columns": [
        {{
            "name": "canonical_column_name",
            "canonical_name": "canonical_column_name",
            "data_type": "string|integer|float|categorical|datetime|boolean",
            "is_required": true,
            "is_key": false,
            "description": "what this column represents",
            "aliases": ["alternative_name_1", "alt_name_2"],
            "validation_rules": {{
                "min_value": null,
                "max_value": null,
                "pattern": null,
                "allowed_values": null
            }}
        }}
    ],
    "business_rules": [
        "rule 1: description",
        "rule 2: description"
    ],
    "relationships": ["column_a relates to column_b: description"],
    "ai_notes": "any additional insights about the schema"
}}""",

        "ai_generate_mapping_table": """You are a data standardization expert. Given raw data value distributions and knowledge from prior runs, generate comprehensive value mapping tables.

RAW DATA STATISTICS (value distributions per column):
{data_stats}

KNOWLEDGE FROM PREVIOUS RUNS:
{knowledge_context}

EXISTING MAPPINGS (if upgrading):
{existing_mappings}

TASK: Generate value mapping tables that standardize:
1. Categorical values (abbreviations → full names, case normalization)
2. Region/country codes to standard names
3. Scale labels (numeric ↔ descriptive)
4. Date format variations
5. Boolean representations (Y/N, 1/0, True/False → standard)
6. Any other value standardization needed

Use knowledge bag to prefer mappings that worked before.

RESPOND IN STRICT JSON:
{{
    "mapping_tables": {{
        "column_name": {{
            "raw_value_1": "standardized_value_1",
            "raw_value_2": "standardized_value_2"
        }}
    }},
    "scale_definitions": {{
        "column_name": {{
            "source_range": [1, 5],
            "target_range": [0, 100],
            "labels": {{"1": "Very Low", "5": "Very High"}}
        }}
    }},
    "date_formats_detected": {{
        "column_name": "detected_format_string"
    }},
    "ai_notes": "insights about the mapping decisions"
}}""",

        "ai_generate_validation_rules": """You are a data quality expert. Given raw data statistics and knowledge from prior runs, generate comprehensive validation rules.

RAW DATA STATISTICS:
{data_stats}

KNOWLEDGE FROM PREVIOUS RUNS:
{knowledge_context}

EXISTING RULES (if upgrading):
{existing_rules}

TASK: Generate validation rules that:
1. Define acceptable ranges for numeric columns
2. Specify required fields and their constraints
3. Set up cross-column consistency checks
4. Define format patterns for dates, IDs, codes
5. Establish business rules based on data patterns
6. Set threshold for missing value acceptability per column

RESPOND IN STRICT JSON:
{{
    "validation_rules": [
        {{
            "rule_id": "unique_id",
            "column": "column_name",
            "rule_type": "range|pattern|required|uniqueness|cross_column|business_logic",
            "description": "human readable description",
            "parameters": {{
                "min": null,
                "max": null,
                "pattern": null,
                "allowed_values": null,
                "related_column": null,
                "max_missing_pct": 20.0
            }},
            "severity": "blocking|warning|info",
            "auto_fix": true,
            "fix_strategy": "description of how to fix violations"
        }}
    ],
    "cross_column_rules": [
        {{
            "rule_id": "cross_1",
            "columns": ["col_a", "col_b"],
            "description": "relationship between columns",
            "validation_logic": "col_a <= col_b"
        }}
    ],
    "ai_notes": "additional validation insights"
}}""",

        "ai_synthesize_knowledge": """You are an AI memory system for a data harmonization pipeline. Your job is to synthesize the knowledge bag into an actionable context brief.

FULL KNOWLEDGE BAG:
{knowledge_bag}

CURRENT TASK: {current_task}
CURRENT DATA STATS (if available): {current_stats}

TASK: Create a concise, actionable context brief that:
1. Summarizes the most relevant past experiences for THIS task
2. Highlights patterns that are likely to recur
3. Lists proven column mappings with high confidence
4. Notes known data quality pitfalls
5. Suggests proactive actions based on history
6. Identifies if the current dataset is similar to any past dataset

RESPOND IN STRICT JSON:
{{
    "context_brief": "2-3 paragraph natural language summary for AI agents to use as context",
    "relevant_mappings": [
        {{"source": "col", "target": "canonical", "confidence": 0.95, "from_dataset": "name"}}
    ],
    "known_pitfalls": ["pitfall 1 with explanation", "pitfall 2"],
    "recommended_strategies": ["strategy 1", "strategy 2"],
    "similar_past_datasets": [
        {{"name": "dataset_name", "similarity_reason": "why similar", "outcome": "what happened"}}
    ],
    "proactive_actions": ["action to take before processing"],
    "confidence_in_brief": 0.85
}}""",

        "ai_narrate_data_profile": """You are a data storyteller. Given raw statistics about a dataset, create a compelling, clear natural language profile.

DATASET STATISTICS:
{data_stats}

KNOWLEDGE CONTEXT (what we know from past runs):
{knowledge_context}

TASK: Write a natural language data profile that:
1. Describes the dataset in plain English (what it appears to be about)
2. Highlights key characteristics (size, completeness, data types)
3. Points out notable patterns or anomalies
4. Compares to historical datasets if similar ones exist
5. Flags potential issues a human should know about
6. Suggests what this data could be used for

RESPOND IN STRICT JSON:
{{
    "narrative_profile": "3-5 paragraph natural language description of the dataset",
    "key_characteristics": [
        {{"aspect": "completeness", "finding": "description", "severity": "good|warning|critical"}}
    ],
    "data_story": "1-2 sentence summary suitable for a dashboard headline",
    "anomaly_alerts": ["alert 1", "alert 2"],
    "comparison_to_history": "how this dataset compares to past datasets (if applicable)",
    "suggested_use_cases": ["use case 1", "use case 2"],
    "confidence": 0.85
}}""",

        "ai_diagnose_failure": """You are a data pipeline debugger. A pipeline stage has failed or produced poor results. Diagnose the issue and suggest recovery.

FAILED STAGE: {stage}
ERROR DETAILS: {error_details}
PIPELINE STATE AT FAILURE: {pipeline_state}

DATA STATISTICS:
{data_stats}

KNOWLEDGE FROM PREVIOUS RUNS:
{knowledge_context}

TASK: Diagnose the failure and suggest recovery:
1. What is the root cause?
2. Has this happened before with similar data?
3. Can it be auto-recovered? How?
4. What parameters should be adjusted?
5. Should we skip this stage and continue?

RESPOND IN STRICT JSON:
{{
    "diagnosis": "root cause explanation",
    "seen_before": true,
    "similar_failures": ["past failure descriptions"],
    "recovery_possible": true,
    "recovery_strategy": {{
        "action": "retry|skip|adjust_params|manual_review",
        "parameter_changes": {{}},
        "code_fix": "specific code to apply or null",
        "expected_outcome": "what should happen after recovery"
    }},
    "preventive_measures": ["how to prevent this in future"],
    "knowledge_bag_update": "insight to store for future"
}}"""
    }
    
    def __init__(self):
        """Initialize the LLM Reasoning Agent"""
        super().__init__(
            name="LLMReasoningAgent",
            confidence_threshold=0.80,
            max_retries=3
        )
    
    def get_prompt_template(self) -> str:
        """Get the default prompt template"""
        return self.PROMPT_TEMPLATES["column_mapping"]
    
    def execute(self, *args, **kwargs) -> AgentResponse:
        """
        Execute is not directly used - this agent provides utility methods.
        """
        raise NotImplementedError(
            "LLMReasoningAgent provides utility methods, not direct execution. "
            "Use specific methods like infer_column_mappings() instead."
        )
    
    def infer_column_mappings(
        self,
        source_columns: List[Dict[str, Any]],
        master_columns: List[Dict[str, Any]]
    ) -> Tuple[Dict[str, Any], float]:
        """
        Use LLM to infer mappings between source and master columns.
        
        Args:
            source_columns: List of source column info dicts
            master_columns: List of master schema column info dicts
            
        Returns:
            Tuple of (mapping results dict, tokens used)
        """
        self.logger.info("Inferring column mappings with LLM")
        
        prompt = self.PROMPT_TEMPLATES["column_mapping"].format(
            source_columns=json.dumps(source_columns, indent=2),
            master_columns=json.dumps(master_columns, indent=2)
        )
        
        messages = [
            {"role": "system", "content": "You are a data engineering expert. Always respond in valid JSON format."},
            {"role": "user", "content": prompt}
        ]
        
        response, tokens = self.call_llm(messages, purpose="column_mapping_inference")
        
        # Parse JSON response
        result = self._parse_json_response(response)
        
        self.add_audit_entry(
            action="Inferred column mappings",
            status=ProcessingStatus.COMPLETED,
            confidence_score=result.get("overall_confidence", 0),
            details=f"Mapped {len(result.get('mappings', []))} columns"
        )
        
        return result, tokens
    
    def explain_anomalies(
        self,
        column_name: str,
        data_type: str,
        expected_range: str,
        anomalies: List[Dict[str, Any]],
        sample_values: List[Any]
    ) -> Tuple[Dict[str, Any], float]:
        """
        Use LLM to explain detected anomalies.
        
        Args:
            column_name: Name of the column with anomalies
            data_type: Data type of the column
            expected_range: Expected value range
            anomalies: List of detected anomalies
            sample_values: Sample values from the column
            
        Returns:
            Tuple of (analysis result dict, tokens used)
        """
        self.logger.info(f"Analyzing anomalies for column: {column_name}")
        
        prompt = self.PROMPT_TEMPLATES["anomaly_explanation"].format(
            column_name=column_name,
            data_type=data_type,
            expected_range=expected_range,
            anomalies=json.dumps(anomalies, indent=2),
            sample_values=json.dumps(sample_values[:20], default=str)
        )
        
        messages = [
            {"role": "system", "content": "You are a data quality expert. Always respond in valid JSON format."},
            {"role": "user", "content": prompt}
        ]
        
        response, tokens = self.call_llm(messages, purpose="anomaly_explanation")
        
        result = self._parse_json_response(response)
        
        self.add_audit_entry(
            action=f"Explained anomalies for {column_name}",
            status=ProcessingStatus.COMPLETED,
            confidence_score=result.get("anomaly_analysis", [{}])[0].get("confidence", 0) if result.get("anomaly_analysis") else 0
        )
        
        return result, tokens
    
    def resolve_ambiguity(
        self,
        source_column: str,
        sample_values: List[Any],
        candidate_targets: List[Dict[str, Any]],
        context: str = ""
    ) -> Tuple[Dict[str, Any], float]:
        """
        Use LLM to resolve ambiguous column mappings.
        
        Args:
            source_column: Source column name
            sample_values: Sample values from the source column
            candidate_targets: List of potential target column info
            context: Additional context for decision making
            
        Returns:
            Tuple of (resolution result dict, tokens used)
        """
        self.logger.info(f"Resolving ambiguity for column: {source_column}")
        
        prompt = self.PROMPT_TEMPLATES["ambiguity_resolution"].format(
            source_column=source_column,
            sample_values=json.dumps(sample_values[:15], default=str),
            candidate_targets=json.dumps(candidate_targets, indent=2),
            context=context or "No additional context provided"
        )
        
        messages = [
            {"role": "system", "content": "You are a data harmonization expert. Always respond in valid JSON format."},
            {"role": "user", "content": prompt}
        ]
        
        response, tokens = self.call_llm(messages, purpose="ambiguity_resolution")
        
        result = self._parse_json_response(response)
        
        self.add_audit_entry(
            action=f"Resolved ambiguity for {source_column}",
            status=ProcessingStatus.COMPLETED,
            confidence_score=result.get("confidence", 0),
            details=f"Selected target: {result.get('selected_target', 'unknown')}"
        )
        
        return result, tokens
    
    def analyze_data_quality(
        self,
        dataset_summary: Dict[str, Any],
        column_statistics: List[Dict[str, Any]],
        business_rules: List[str]
    ) -> Tuple[Dict[str, Any], float]:
        """
        Use LLM to perform comprehensive data quality analysis.
        
        Args:
            dataset_summary: Summary of the dataset
            column_statistics: Statistics for each column
            business_rules: List of business rules to check
            
        Returns:
            Tuple of (analysis result dict, tokens used)
        """
        self.logger.info("Performing LLM-based data quality analysis")
        
        prompt = self.PROMPT_TEMPLATES["data_quality_analysis"].format(
            dataset_summary=json.dumps(dataset_summary, indent=2),
            column_statistics=json.dumps(column_statistics[:20], indent=2),  # Limit to avoid token overflow
            business_rules=json.dumps(business_rules)
        )
        
        messages = [
            {"role": "system", "content": "You are a data quality analyst. Always respond in valid JSON format."},
            {"role": "user", "content": prompt}
        ]
        
        response, tokens = self.call_llm(messages, purpose="data_quality_analysis")
        
        result = self._parse_json_response(response)
        
        self.add_audit_entry(
            action="Completed LLM data quality analysis",
            status=ProcessingStatus.COMPLETED,
            confidence_score=result.get("overall_quality_score", 0) / 100,
            details=f"Quality score: {result.get('overall_quality_score', 0)}"
        )
        
        return result, tokens
    
    def infer_schema(
        self,
        column_name: str,
        sample_values: List[Any],
        value_counts: Dict[str, int]
    ) -> Tuple[Dict[str, Any], float]:
        """
        Use LLM to infer schema for a column.
        
        Args:
            column_name: Name of the column
            sample_values: Sample values from the column
            value_counts: Value frequency counts
            
        Returns:
            Tuple of (inferred schema dict, tokens used)
        """
        self.logger.info(f"Inferring schema for column: {column_name}")
        
        prompt = self.PROMPT_TEMPLATES["schema_inference"].format(
            column_name=column_name,
            sample_values=json.dumps(sample_values[:30], default=str),
            value_counts=json.dumps(dict(list(value_counts.items())[:20]))
        )
        
        messages = [
            {"role": "system", "content": "You are a data architect. Always respond in valid JSON format."},
            {"role": "user", "content": prompt}
        ]
        
        response, tokens = self.call_llm(messages, purpose="schema_inference")
        
        result = self._parse_json_response(response)
        
        self.add_audit_entry(
            action=f"Inferred schema for {column_name}",
            status=ProcessingStatus.COMPLETED,
            confidence_score=result.get("confidence", 0)
        )
        
        return result, tokens
    
    def suggest_transformation(
        self,
        source_column: str,
        source_type: str,
        source_samples: List[Any],
        target_column: str,
        target_type: str,
        target_constraints: Dict[str, Any]
    ) -> Tuple[Dict[str, Any], float]:
        """
        Use LLM to suggest data transformation logic.
        
        Args:
            source_column: Source column name
            source_type: Source data type
            source_samples: Sample source values
            target_column: Target column name
            target_type: Target data type
            target_constraints: Target constraints
            
        Returns:
            Tuple of (transformation suggestion dict, tokens used)
        """
        self.logger.info(f"Suggesting transformation: {source_column} -> {target_column}")
        
        prompt = self.PROMPT_TEMPLATES["transformation_suggestion"].format(
            source_column=source_column,
            source_type=source_type,
            source_samples=json.dumps(source_samples[:20], default=str),
            target_column=target_column,
            target_type=target_type,
            target_constraints=json.dumps(target_constraints)
        )
        
        messages = [
            {"role": "system", "content": "You are a data transformation expert. Always respond in valid JSON format."},
            {"role": "user", "content": prompt}
        ]
        
        response, tokens = self.call_llm(messages, purpose="transformation_suggestion")
        
        result = self._parse_json_response(response)
        
        self.add_audit_entry(
            action=f"Suggested transformation for {source_column}",
            status=ProcessingStatus.COMPLETED,
            confidence_score=result.get("confidence", 0)
        )
        
        return result, tokens

    def generate_agentic_code(
        self,
        stats_before: Dict[str, Any],
        dq_before: Dict[str, Any],
        last_error: Optional[str] = None,
        iteration: int = 1,
        learned_format_fixes: Optional[List[Dict[str, Any]]] = None,
    ) -> Tuple[Dict[str, Any], float]:
        """
        Ask the LLM to generate concrete Python code that operates on df
        to improve data quality, based on summary statistics, previous
        error (if any), and learned format fixes from past runs.
        """
        self.logger.info(f"Generating agentic code for iteration {iteration}")

        learned_text: str
        if learned_format_fixes:
            lines = [
                f"- Column '{e.get('column', '?')}': {e.get('problem', '')} -> fix: {e.get('fix', '')}"
                for e in learned_format_fixes[-15:]
            ]
            learned_text = "\n".join(lines) if lines else "None yet."
        else:
            learned_text = "None yet."

        prompt = self.PROMPT_TEMPLATES["agentic_code_improvement"].format(
            iteration=iteration,
            learned_format_fixes=learned_text,
            stats_before=json.dumps(stats_before, indent=2),
            dq_before=json.dumps(dq_before, indent=2),
            last_error=json.dumps(last_error or "", ensure_ascii=False),
        )

        messages = [
            {
                "role": "system",
                "content": (
                    "You are a senior data engineer. "
                    "Always respond with STRICT, VALID JSON exactly matching the requested schema. "
                    "Never include comments or markdown code fences."
                ),
            },
            {"role": "user", "content": prompt},
        ]

        response, tokens = self.call_llm(messages, purpose="agentic_code_generation")
        result = self._parse_json_response(response)

        self.add_audit_entry(
            action=f"Generated agentic code (iteration {iteration})",
            status=ProcessingStatus.COMPLETED,
            confidence_score=result.get("confidence", 0),
            details=result.get("description", "")[:300],
        )

        return result, tokens

    def schema_validation_from_knowledge(
        self,
        knowledge_bag: Dict[str, Any],
        current_stats: Dict[str, Any],
        master_schema: Dict[str, Any],
    ) -> Tuple[Dict[str, Any], int]:
        """
        AI-driven schema validation using knowledge bag (learned from past runs) and current data stats.
        Returns (result with mappings, validation_errors, validation_warnings), tokens_used.
        """
        self.logger.info("Running AI-driven schema validation from knowledge bag and current stats")

        # Compact summary of knowledge bag (no huge payloads)
        kb = knowledge_bag or {}
        datasets = kb.get("datasets") or {}
        learned = kb.get("learned_mappings") or []
        schema_diffs = kb.get("schema_diffs") or []
        knowledge_bag_summary = {
            "datasets_seen": list(datasets.keys()),
            "dataset_columns": {k: v.get("columns", [])[:15] for k, v in list(datasets.items())[:5]},
            "learned_mappings_recent": [
                {"source": m.get("source_column"), "target": m.get("target_column"), "confidence": m.get("confidence")}
                for m in learned[-30:]
            ],
            "schema_diffs_recent": [{"dataset": d.get("dataset"), "missing_in_source": d.get("missing_in_source", [])[:5], "extra_in_source": d.get("extra_in_source", [])[:5]} for d in schema_diffs[-10:]],
        }

        # Master schema: list of column names + types
        master_cols = master_schema.get("columns") or []
        master_schema_summary = [
            {"name": c.get("name"), "data_type": c.get("data_type"), "aliases": (c.get("aliases") or [])[:5]}
            for c in (master_cols if isinstance(master_cols, list) else list(master_cols))[:50]
        ]
        if not master_schema_summary and isinstance(master_schema.get("columns"), dict):
            master_schema_summary = [{"name": k, "data_type": "unknown"} for k in list(master_schema["columns"].keys())[:50]]

        prompt = self.PROMPT_TEMPLATES["schema_validation_from_knowledge"].format(
            knowledge_bag_summary=json.dumps(knowledge_bag_summary, indent=2),
            master_schema_summary=json.dumps(master_schema_summary, indent=2),
            current_stats=json.dumps(current_stats, indent=2),
        )
        messages = [
            {"role": "system", "content": "You are a data engineer. Respond with valid JSON only. No markdown, no explanation."},
            {"role": "user", "content": prompt},
        ]
        response, tokens = self.call_llm(messages, purpose="schema_validation_from_knowledge")
        result = self._parse_json_response(response)

        # Normalize to shape app expects: column_mappings with source_column, target_column, confidence, reasoning
        mappings = result.get("mappings") or []
        column_mappings = []
        for m in mappings:
            column_mappings.append({
                "source_column": m.get("source_column") or m.get("source"),
                "target_column": m.get("target_column") or m.get("target") or "UNMAPPED",
                "confidence": float(m.get("confidence", 0.8)),
                "reasoning": m.get("reasoning") or "",
            })
        out = {
            "column_mappings": column_mappings,
            "validation_errors": result.get("validation_errors") or [],
            "validation_warnings": result.get("validation_warnings") or [],
            "analysis_summary": result.get("analysis_summary") or "",
        }
        self.add_audit_entry(
            action="Schema validation from knowledge",
            status=ProcessingStatus.COMPLETED,
            confidence_score=0.85,
            details=f"{len(column_mappings)} mappings",
        )
        return out, tokens

    def suggest_harmonization_options(
        self,
        knowledge_bag: Dict[str, Any],
        current_stats: Dict[str, Any],
    ) -> Tuple[Dict[str, Any], int]:
        """
        AI-driven harmonization options from knowledge bag + current data stats.
        Returns (options dict to merge into harmonization_options, tokens_used).
        """
        self.logger.info("Suggesting harmonization options from knowledge bag and current stats")
        kb = knowledge_bag or {}
        imputation = kb.get("imputation_overrides") or []
        learned = kb.get("learned_mappings") or []
        knowledge_bag_summary = {
            "imputation_overrides_recent": [{"column": e.get("column"), "strategy": e.get("strategy")} for e in imputation[-20:]],
            "learned_mappings_count": len(learned),
        }
        prompt = self.PROMPT_TEMPLATES["suggest_harmonization_options"].format(
            knowledge_bag_summary=json.dumps(knowledge_bag_summary, indent=2),
            current_stats=json.dumps(current_stats, indent=2),
        )
        messages = [
            {"role": "system", "content": "You are a data engineer. Respond with valid JSON only. No markdown."},
            {"role": "user", "content": prompt},
        ]
        response, tokens = self.call_llm(messages, purpose="suggest_harmonization_options")
        result = self._parse_json_response(response)
        options = {
            "column_strategies": result.get("column_strategies") or {},
            "standardize_cols": result.get("standardize_cols", True),
            "remove_special": result.get("remove_special", True),
            "date_standardize": result.get("date_standardize", True),
            "country_mapping": result.get("country_mapping", True),
            "category_mapping": result.get("category_mapping", True),
            "default_numeric": result.get("default_numeric") or "Replace with MEAN",
            "default_text": result.get("default_text") or "Replace with 'Unknown'",
        }
        self.add_audit_entry(
            action="Suggested harmonization options",
            status=ProcessingStatus.COMPLETED,
            confidence_score=0.85,
        )
        return options, tokens
    
    # =================================================================
    # NEW AI-POWERED METHODS
    # =================================================================

    def ai_supervisor_decision(
        self,
        stage: str,
        confidence: float,
        agent_result_summary: Dict[str, Any],
        knowledge_bag: Dict[str, Any],
        current_issues: List[str],
    ) -> Tuple[Dict[str, Any], int]:
        """
        AI-powered supervisor decision using knowledge bag context.
        Replaces rule-based go/no-go with intelligent reasoning.
        """
        self.logger.info(f"AI supervisor decision for stage: {stage}")
        kb = knowledge_bag or {}
        datasets = kb.get("datasets") or {}
        schema_diffs = kb.get("schema_diffs") or []

        # Compute average quality from past runs stored in knowledge bag
        past_qualities = []
        for d in datasets.values():
            q = d.get("quality_score")
            if q is not None:
                past_qualities.append(float(q))
        avg_quality = f"{sum(past_qualities)/len(past_qualities):.1f}" if past_qualities else "No history"

        # Common issues from schema diffs
        all_missing = []
        for diff in schema_diffs[-10:]:
            all_missing.extend(diff.get("missing_in_source", []))
        common_issues = list(set(all_missing))[:10] if all_missing else ["No common issues recorded"]

        prompt = self.PROMPT_TEMPLATES["ai_supervisor_decision"].format(
            stage=stage,
            confidence=f"{confidence:.2%}",
            agent_result_summary=json.dumps(agent_result_summary, indent=2, default=str),
            knowledge_context=json.dumps({
                "total_datasets_processed": len(datasets),
                "learned_mappings_count": len(kb.get("learned_mappings") or []),
                "format_fixes_count": len(kb.get("learned_format_fixes") or []),
            }, indent=2),
            datasets_seen=json.dumps(list(datasets.keys())[:10]),
            common_issues=json.dumps(common_issues),
            avg_quality=avg_quality,
            current_issues=json.dumps(current_issues[:10]),
        )
        messages = [
            {"role": "system", "content": "You are a senior data pipeline supervisor. Respond with valid JSON only."},
            {"role": "user", "content": prompt},
        ]
        response, tokens = self.call_llm(messages, purpose="ai_supervisor_decision")
        result = self._parse_json_response(response)
        self.add_audit_entry(
            action=f"AI supervisor decision for {stage}",
            status=ProcessingStatus.COMPLETED,
            confidence_score=result.get("confidence", confidence),
            details=f"Decision: {result.get('decision', 'unknown')} | Risk: {result.get('risk_level', 'unknown')}",
        )
        return result, tokens

    def ai_reflect_on_run(
        self,
        pipeline_summary: Dict[str, Any],
        stages_summary: Dict[str, Any],
        sv_confidence: float,
        dq_score: float,
        harm_confidence: float,
        final_confidence: float,
        issues_encountered: List[str],
        transformations_applied: List[str],
        knowledge_before: Dict[str, Any],
    ) -> Tuple[Dict[str, Any], int]:
        """
        Post-run AI reflection that extracts learnings for the knowledge bag.
        """
        self.logger.info("Running AI post-run reflection")
        prompt = self.PROMPT_TEMPLATES["ai_reflect_on_run"].format(
            pipeline_summary=json.dumps(pipeline_summary, indent=2, default=str),
            stages_summary=json.dumps(stages_summary, indent=2, default=str),
            sv_confidence=f"{sv_confidence:.2%}",
            dq_score=f"{dq_score:.1f}",
            harm_confidence=f"{harm_confidence:.2%}",
            final_confidence=f"{final_confidence:.2%}",
            issues_encountered=json.dumps(issues_encountered[:20]),
            transformations_applied=json.dumps(transformations_applied[:20]),
            knowledge_before=json.dumps({
                "datasets_count": len((knowledge_before or {}).get("datasets", {})),
                "learned_mappings_count": len((knowledge_before or {}).get("learned_mappings", [])),
                "format_fixes_count": len((knowledge_before or {}).get("learned_format_fixes", [])),
            }, indent=2),
        )
        messages = [
            {"role": "system", "content": "You are an AI reflection system. Analyze the pipeline run and provide structured insights. Respond with valid JSON only."},
            {"role": "user", "content": prompt},
        ]
        response, tokens = self.call_llm(messages, purpose="ai_reflection")
        result = self._parse_json_response(response)
        self.add_audit_entry(
            action="AI post-run reflection",
            status=ProcessingStatus.COMPLETED,
            confidence_score=0.9,
            details=f"Assessment: {result.get('run_assessment', 'unknown')}",
        )
        return result, tokens

    def ai_generate_master_schema(
        self,
        data_stats: Dict[str, Any],
        knowledge_context: Dict[str, Any],
        existing_schema: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, Any], int]:
        """
        AI-driven master schema generation from raw data statistics and knowledge bag.
        """
        self.logger.info("AI generating master schema from data stats + knowledge bag")
        prompt = self.PROMPT_TEMPLATES["ai_generate_master_schema"].format(
            data_stats=json.dumps(data_stats, indent=2, default=str),
            knowledge_context=json.dumps({
                "datasets_seen": list((knowledge_context or {}).get("datasets", {}).keys())[:10],
                "learned_mappings": (knowledge_context or {}).get("learned_mappings", [])[-20:],
                "schema_diffs": (knowledge_context or {}).get("schema_diffs", [])[-5:],
            }, indent=2, default=str),
            existing_schema=json.dumps(existing_schema or {}, indent=2, default=str),
        )
        messages = [
            {"role": "system", "content": "You are a senior data architect. Generate a comprehensive master schema. Respond with valid JSON only."},
            {"role": "user", "content": prompt},
        ]
        response, tokens = self.call_llm(messages, purpose="ai_generate_master_schema")
        result = self._parse_json_response(response)
        self.add_audit_entry(
            action="AI-generated master schema",
            status=ProcessingStatus.COMPLETED,
            confidence_score=0.85,
            details=f"Generated schema with {len(result.get('columns', []))} columns",
        )
        return result, tokens

    def ai_generate_mapping_table(
        self,
        data_stats: Dict[str, Any],
        knowledge_context: Dict[str, Any],
        existing_mappings: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, Any], int]:
        """
        AI-driven mapping table generation from data + knowledge bag.
        """
        self.logger.info("AI generating mapping tables from data stats + knowledge bag")
        prompt = self.PROMPT_TEMPLATES["ai_generate_mapping_table"].format(
            data_stats=json.dumps(data_stats, indent=2, default=str),
            knowledge_context=json.dumps({
                "level_suggestions": (knowledge_context or {}).get("level_suggestions", [])[-20:],
                "learned_mappings": (knowledge_context or {}).get("learned_mappings", [])[-20:],
            }, indent=2, default=str),
            existing_mappings=json.dumps(existing_mappings or {}, indent=2, default=str),
        )
        messages = [
            {"role": "system", "content": "You are a data standardization expert. Generate mapping tables. Respond with valid JSON only."},
            {"role": "user", "content": prompt},
        ]
        response, tokens = self.call_llm(messages, purpose="ai_generate_mapping_table")
        result = self._parse_json_response(response)
        self.add_audit_entry(
            action="AI-generated mapping tables",
            status=ProcessingStatus.COMPLETED,
            confidence_score=0.85,
        )
        return result, tokens

    def ai_generate_validation_rules(
        self,
        data_stats: Dict[str, Any],
        knowledge_context: Dict[str, Any],
        existing_rules: Optional[List[Dict[str, Any]]] = None,
    ) -> Tuple[Dict[str, Any], int]:
        """
        AI-driven validation rule generation from data + knowledge bag.
        """
        self.logger.info("AI generating validation rules from data stats + knowledge bag")
        prompt = self.PROMPT_TEMPLATES["ai_generate_validation_rules"].format(
            data_stats=json.dumps(data_stats, indent=2, default=str),
            knowledge_context=json.dumps({
                "schema_diffs": (knowledge_context or {}).get("schema_diffs", [])[-5:],
                "imputation_overrides": (knowledge_context or {}).get("imputation_overrides", [])[-10:],
            }, indent=2, default=str),
            existing_rules=json.dumps(existing_rules or [], indent=2, default=str),
        )
        messages = [
            {"role": "system", "content": "You are a data quality expert. Generate validation rules. Respond with valid JSON only."},
            {"role": "user", "content": prompt},
        ]
        response, tokens = self.call_llm(messages, purpose="ai_generate_validation_rules")
        result = self._parse_json_response(response)
        self.add_audit_entry(
            action="AI-generated validation rules",
            status=ProcessingStatus.COMPLETED,
            confidence_score=0.85,
            details=f"Generated {len(result.get('validation_rules', []))} rules",
        )
        return result, tokens

    def ai_synthesize_knowledge(
        self,
        knowledge_bag: Dict[str, Any],
        current_task: str = "data harmonization",
        current_stats: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, Any], int]:
        """
        Synthesize the knowledge bag into an actionable context brief.
        Called before pipeline runs to give agents relevant context.
        """
        self.logger.info("AI synthesizing knowledge bag into context brief")
        # Compact the knowledge bag to fit in context window
        kb = knowledge_bag or {}
        compact_kb = {
            "version": kb.get("version", "1.0"),
            "datasets": {k: {"columns": v.get("columns", [])[:10], "last_seen": v.get("last_seen")}
                        for k, v in list((kb.get("datasets") or {}).items())[:5]},
            "learned_mappings_recent": (kb.get("learned_mappings") or [])[-15:],
            "schema_diffs_recent": (kb.get("schema_diffs") or [])[-5:],
            "imputation_overrides": (kb.get("imputation_overrides") or [])[-10:],
            "learned_format_fixes": (kb.get("learned_format_fixes") or [])[-10:],
            "ai_insights": (kb.get("ai_insights") or [])[-5:],
        }
        prompt = self.PROMPT_TEMPLATES["ai_synthesize_knowledge"].format(
            knowledge_bag=json.dumps(compact_kb, indent=2, default=str),
            current_task=current_task,
            current_stats=json.dumps(current_stats or {}, indent=2, default=str),
        )
        messages = [
            {"role": "system", "content": "You are an AI memory system. Synthesize knowledge into actionable context. Respond with valid JSON only."},
            {"role": "user", "content": prompt},
        ]
        response, tokens = self.call_llm(messages, purpose="ai_synthesize_knowledge")
        result = self._parse_json_response(response)
        self.add_audit_entry(
            action="AI knowledge synthesis",
            status=ProcessingStatus.COMPLETED,
            confidence_score=result.get("confidence_in_brief", 0.85),
        )
        return result, tokens

    def ai_narrate_data_profile(
        self,
        data_stats: Dict[str, Any],
        knowledge_context: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, Any], int]:
        """
        Generate a natural language data profile narrative.
        """
        self.logger.info("AI generating data profile narrative")
        kb = knowledge_context or {}
        prompt = self.PROMPT_TEMPLATES["ai_narrate_data_profile"].format(
            data_stats=json.dumps(data_stats, indent=2, default=str),
            knowledge_context=json.dumps({
                "datasets_seen": list((kb.get("datasets") or {}).keys())[:5],
                "total_runs": len((kb.get("datasets") or {})),
            }, indent=2, default=str),
        )
        messages = [
            {"role": "system", "content": "You are a data storyteller. Create compelling, clear data profiles. Respond with valid JSON only."},
            {"role": "user", "content": prompt},
        ]
        response, tokens = self.call_llm(messages, purpose="ai_narrate_data_profile")
        result = self._parse_json_response(response)
        self.add_audit_entry(
            action="AI data profile narrative",
            status=ProcessingStatus.COMPLETED,
            confidence_score=result.get("confidence", 0.85),
        )
        return result, tokens

    def ai_diagnose_failure(
        self,
        stage: str,
        error_details: str,
        pipeline_state: Dict[str, Any],
        data_stats: Dict[str, Any],
        knowledge_context: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, Any], int]:
        """
        AI-powered failure diagnosis and recovery suggestion.
        """
        self.logger.info(f"AI diagnosing failure at stage: {stage}")
        kb = knowledge_context or {}
        prompt = self.PROMPT_TEMPLATES["ai_diagnose_failure"].format(
            stage=stage,
            error_details=str(error_details)[:2000],
            pipeline_state=json.dumps(pipeline_state, indent=2, default=str),
            data_stats=json.dumps(data_stats, indent=2, default=str),
            knowledge_context=json.dumps({
                "datasets_processed": len(kb.get("datasets") or {}),
                "schema_diffs": (kb.get("schema_diffs") or [])[-3:],
            }, indent=2, default=str),
        )
        messages = [
            {"role": "system", "content": "You are a data pipeline debugger. Diagnose failures and suggest recovery. Respond with valid JSON only."},
            {"role": "user", "content": prompt},
        ]
        response, tokens = self.call_llm(messages, purpose="ai_diagnose_failure")
        result = self._parse_json_response(response)
        self.add_audit_entry(
            action=f"AI failure diagnosis for {stage}",
            status=ProcessingStatus.COMPLETED,
            confidence_score=0.80,
            details=f"Recovery possible: {result.get('recovery_possible', False)}",
        )
        return result, tokens

    def _parse_json_response(self, response: str) -> Dict[str, Any]:
        """
        Parse JSON from LLM response, handling common issues.
        
        Args:
            response: Raw LLM response string
            
        Returns:
            Parsed dictionary
        """
        try:
            # Try direct parsing first
            return json.loads(response)
        except json.JSONDecodeError:
            # Try to extract JSON from markdown code blocks
            json_match = re.search(r'```(?:json)?\s*([\s\S]*?)\s*```', response)
            if json_match:
                try:
                    return json.loads(json_match.group(1))
                except json.JSONDecodeError:
                    pass
            
            # Try to find JSON object in the response
            json_match = re.search(r'\{[\s\S]*\}', response)
            if json_match:
                try:
                    return json.loads(json_match.group())
                except json.JSONDecodeError:
                    pass
            
            self.logger.warning("Failed to parse LLM response as JSON, returning raw response")
            return {"raw_response": response, "parse_error": True}
    
    def custom_reasoning(
        self,
        prompt: str,
        system_message: str = "You are an AI assistant helping with data analysis."
    ) -> Tuple[str, int]:
        """
        Perform custom LLM reasoning with a specific prompt.
        
        Args:
            prompt: The user prompt
            system_message: The system message
            
        Returns:
            Tuple of (response content, tokens used)
        """
        messages = [
            {"role": "system", "content": system_message},
            {"role": "user", "content": prompt}
        ]
        
        return self.call_llm(messages, purpose="custom_reasoning")


# Singleton instance for shared usage
_llm_agent_instance: Optional[LLMReasoningAgent] = None


def get_llm_reasoning_agent() -> LLMReasoningAgent:
    """
    Get the singleton LLM Reasoning Agent instance.
    
    Returns:
        LLMReasoningAgent instance
    """
    global _llm_agent_instance
    if _llm_agent_instance is None:
        _llm_agent_instance = LLMReasoningAgent()
    return _llm_agent_instance


