# 🤖 Agentic AI Data Harmonization System

> **Autonomous Data Pipeline powered by Azure OpenAI GPT-5.2 — MIT License — Built for Kantar Hackathon 2026**

An intelligent, agent-based system for automated data ingestion, validation, quality assessment, and harmonization. Built for the Hackathon 2024.

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![Azure OpenAI](https://img.shields.io/badge/Azure-OpenAI-green.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

---

## 📋 Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Features](#features)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Usage](#usage)
- [Agent Documentation](#agent-documentation)
- [Configuration](#configuration)
- [Plugging New Datasets](#plugging-new-datasets)
- [Reports](#reports)
- [Stretch Goals](#stretch-goals)
- [Troubleshooting](#troubleshooting)

---

## 🎯 Overview

The **Agentic AI Data Harmonization System** is an end-to-end intelligent pipeline that:

1. **Ingests** datasets from multiple formats (CSV, Excel, SPSS, JSON)
2. **Validates** structure against master metadata
3. **Assesses** data quality and detects anomalies
4. **Harmonizes** data to a canonical schema
5. **Uses LLM reasoning** for ambiguity resolution
6. **Orchestrates** via a Supervisor Agent
7. **Produces** comprehensive reports and audit trails

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────────────┐
│                     SUPERVISOR ORCHESTRATOR AGENT                        │
│         (AI-Powered Decisions, Knowledge Synthesis, Reflection)          │
└───────────────────────────────┬─────────────────────────────────────────┘
                                │
    ┌───────────────────────────┼───────────────────────────┐
    │                           │                           │
    ▼                           ▼                           ▼
┌──────────────────┐  ┌──────────────────┐  ┌──────────────────┐
│   STRUCTURAL     │  │   DATA QUALITY   │  │  HARMONIZATION   │
│   VALIDATION     │  │     AGENT        │  │     AGENT        │
│     AGENT        │  │                  │  │                  │
│ + Vector Memory  │  │ + Agentic Loop   │  │ + AI Options     │
└────────┬─────────┘  └────────┬─────────┘  └────────┬─────────┘
         │                     │                     │
         └─────────────────────┼─────────────────────┘
                               │
                ┌──────────────┼──────────────┐
                │              │              │
                ▼              ▼              ▼
     ┌──────────────┐ ┌──────────────┐ ┌──────────────────┐
     │ LLM REASONING│ │ VECTOR       │ │ KNOWLEDGE BAG    │
     │    AGENT     │ │ MEMORY       │ │ (Self-Learning   │
     │ (12+ AI      │ │ (FAISS       │ │  AI Insights,    │
     │  capabilities│ │  Semantic    │ │  Run History,    │
     │  incl. code  │ │  Search)    │ │  Patterns)       │
     │  generation) │ │              │ │                  │
     └──────┬───────┘ └──────────────┘ └──────────────────┘
            │
            ▼
  ┌──────────────────┐
  │   Azure OpenAI   │
  │   GPT-5.2-chat   │
  └──────────────────┘
```

### Agents

| Agent | Responsibility | AI Integration |
|-------|---------------|----------------|
| **SupervisorOrchestratorAgent** | Controls pipeline flow, makes go/no-go decisions, aggregates results | AI-powered decisions, knowledge synthesis, post-run reflection, failure diagnosis |
| **StructuralValidationAgent** | Validates columns against master schema, detects drift | Vector memory semantic matching + LLM inference + auto-learning |
| **DataQualityAgent** | Performs quality checks, outlier detection, business rule validation | LLM anomaly explanation, agentic code cleaning loop |
| **HarmonizationAgent** | Applies transformations, normalizes scales, standardizes values | LLM transformation suggestions, AI harmonization options |
| **LLMReasoningAgent** | Shared utility with 12+ AI capabilities | Column mapping, anomaly explanation, code generation, schema validation, knowledge synthesis, data narration, failure diagnosis, supporting file generation, reflection |

---

## ✨ Features

### Core Capabilities

- ✅ **Multi-format Support**: CSV, Excel (.xlsx, .xls), SPSS (.sav), JSON
- ✅ **Intelligent Column Mapping**: LLM-powered semantic matching
- ✅ **Schema Drift Detection**: Identifies missing, extra, and mismatched fields
- ✅ **Data Quality Analysis**: Missing values, outliers, duplicates, anomalies
- ✅ **Business Rule Validation**: Configurable rules with severity classification
- ✅ **Scale Normalization**: Automatic conversion (e.g., 1-10 → 0-100)
- ✅ **Value Standardization**: Mapping tables for categorical values
- ✅ **Audit Trail**: Complete logging of all agent actions and decisions

### Reports Generated

- 📄 `harmonized.csv` - Harmonized output data
- 📋 `validation_report.json` - Structural validation results
- 📊 `dq_report.json` - Data quality assessment
- 🔄 `harmonization_report.json` - Transformation details
- 📑 `final_audit.html` - Interactive HTML audit report

### AI-Powered Capabilities (NEW)

- 🧠 **AI Supervisor Decisions**: LLM-powered go/no-go decisions using knowledge bag history instead of static rules
- 🔄 **AI Post-Run Reflection**: After every run, AI analyzes what worked, extracts patterns, and updates the knowledge bag
- 📋 **AI Supporting File Generation**: LLM generates master schemas, mapping tables, and validation rules from raw data + knowledge bag
- 📊 **AI Knowledge Synthesis**: Before each run, AI creates a context brief from the knowledge bag for all agents
- 📝 **AI Data Narrator**: Natural language data profiles explaining what your data is, its quality, and anomalies
- 🩺 **AI Failure Diagnosis**: When the pipeline fails, AI diagnoses the root cause and suggests recovery
- 🔗 **Vector Memory Integration**: FAISS-powered semantic column matching in the main pipeline (not just stretch goal)
- 📚 **Self-Learning Knowledge Bag v2.0**: Now stores AI insights, run history, quality rules, and context briefs

### Stretch Goals (Implemented)

- 🧠 **Vector Memory (FAISS)**: Schema history for auto-learning (now integrated into main flow)
- 📱 **Streamlit UI**: Modern web interface for demo

---

## 💻 Installation

### Prerequisites

- Python 3.10 or higher
- Azure OpenAI API access
- pip package manager

### Setup

1. **Clone/Download the project**

```bash
cd "C:\Users\ShindeAnk\Downloads\Agentic AI Traning\Hackathon"
```

2. **Create virtual environment (recommended)**

```bash
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac
```

3. **Install dependencies**

```bash
pip install -r requirements.txt
```

4. **Configure Azure OpenAI API key**

Create a `.env` file in the project root:

```env
AZURE_OPENAI_API_KEY=your-azure-openai-api-key-here
```

Or set as environment variable:

```bash
# Windows CMD
set AZURE_OPENAI_API_KEY=your-api-key

# Windows PowerShell
$env:AZURE_OPENAI_API_KEY="your-api-key"

# Linux/Mac
export AZURE_OPENAI_API_KEY="your-api-key"
```

---

## 🚀 Quick Start

### One-Command Run

```bash
python main.py
```

This will:
1. Auto-detect input files in `data/input/`
2. Create sample data if none exists
3. Run the full harmonization pipeline
4. Generate all reports in `reports/`

### With Specific Input

```bash
python main.py --input "PMI CIV_NT_AQ_CASEDATA_202209.xlsx"
```

### Create Sample Data First

```bash
python main.py --create-sample
```

### Run Streamlit UI

```bash
streamlit run app.py
```

---

## 📖 Usage

### Streamlit UI (Agentic Flow)

For the hackathon demo and most interactive work, use the Streamlit UI:

```bash
streamlit run app.py
```

**Main single‑file flow (Upload & Process tab):**

1. **Upload data** – CSV/Excel/SPSS/JSON.  
2. (Optional) **🧰 Auto‑Build Supporting Files (from Unclean Input)**  
   - *Optional*: only when you want to (re)generate master metadata, mapping tables, validation rules, dictionaries and stats directly from the current upload.  
3. **🧩 Schema Validation (AI‑driven)**  
   - Uses **knowledge bag + master schema + current stats** to propose column mappings and validation notes.  
   - You can accept the AI proposal, or adjust mappings (advanced).  
4. **🧠 Agentic Data Cleaning**  
   - LLM sees **only statistics**, generates Python code, we execute it locally, re‑check quality, and repeat for a few iterations.  
   - All code runs on your machine; only stats + schema go to the API.  
5. **🚀 Start Harmonization**  
   - Loads knowledge bag, asks LLM for **harmonization options** (column strategies, date/country/category mapping flags) from stats + history,  
   - Applies those options locally via `harmonize_data_local`, writes `data/output/harmonized.csv`, and shows a side‑by‑side preview.

**Multi‑Source Harmonization (bottom of the page):**

- Use when you have **historical / current / incremental** files.  
- You can point it at the sample/test files under `data/test_input/`:
  - `test_historical.csv`, `test_current.csv`
  - `test_master_metadata.yaml`, `test_mapping_table.yaml`, `test_validation_rules.yaml`, `test_descriptive_stats.csv`  
- It harmonizes all sources to the master schema and updates the **knowledge bag** so future runs “remember” mappings and schema diffs.

Manual missing‑value overrides and manual schema tweaks are available only as **advanced** controls; by default, the system is driven by **agents + knowledge bag + data stats + API**, with all transformations executed locally.

### Command Line Interface

```bash
python main.py [OPTIONS]
```

**Options:**

| Option | Description |
|--------|-------------|
| `--input, -i` | Path to input data file |
| `--output, -o` | Path for harmonized output file |
| `--schema, -s` | Master schema name (default: `master_schema`) |
| `--mappings, -m` | Mapping tables name (default: `mapping_tables`) |
| `--rules, -r` | Business rules (semicolon-separated) |
| `--create-sample` | Create sample data and metadata |
| `--verbose, -v` | Enable verbose output |

**Examples:**

```bash
# Process specific file
python main.py --input data/survey.csv

# Specify output location
python main.py --input data.xlsx --output results/harmonized.csv

# Custom schema and rules
python main.py --input data.csv --schema custom_schema --rules "min 100 records;satisfaction range 1-10"
```

### Programmatic Usage

```python
from agents.supervisor_agent import SupervisorOrchestratorAgent

# Initialize supervisor
supervisor = SupervisorOrchestratorAgent()

# Run pipeline
result = supervisor.execute(
    input_file="data/input/raw.csv",
    master_schema_name="master_schema",
    mapping_tables_name="mapping_tables",
    business_rules=["Minimum 30 records required"],
    output_file="data/output/harmonized.csv"
)

# Check result
if result.success:
    print(f"Quality Score: {result.result['final_quality_score']}")
    print(f"Output: {result.result['output_file']}")
```

---

## 🤖 Agent Documentation

### StructuralValidationAgent

**Purpose**: Validates dataset structure against master metadata.

**Key Methods:**
- `execute(df, master_schema, metadata)` - Run validation
- `validate_single_column(source_column, master_schema)` - Validate one column

**Output**: `SchemaValidationResult` with:
- Column mappings with confidence scores
- Schema drift analysis
- Missing/extra columns
- Type mismatches

### DataQualityAgent

**Purpose**: Comprehensive data quality assessment.

**Key Methods:**
- `execute(df, master_schema, business_rules, column_mappings)` - Full analysis
- `quick_assessment(df)` - Fast quality check without LLM

**Output**: `DataQualityReport` with:
- Quality score (0-100)
- Column statistics
- Issues by severity (blocking/fixable/ignorable)
- LLM recommendations

### HarmonizationAgent

**Purpose**: Transforms data to canonical schema.

**Key Methods:**
- `execute(df, column_mappings, master_schema, mapping_tables, output_path)` - Full harmonization
- `harmonize_single_column(series, source_name, target_name, target_type, mapping_table)` - Single column

**Output**: `HarmonizationResult` with:
- Transformation summaries
- Before/after comparison
- Applied mappings
- Output file path

### SupervisorOrchestratorAgent

**Purpose**: Orchestrates entire pipeline.

**Key Methods:**
- `execute(input_file, master_schema_name, mapping_tables_name, business_rules, output_file)` - Run pipeline
- `run_quick_validation(input_file)` - Quick validation only

**Output**: `PipelineResult` with:
- All agent results
- Supervisor decisions
- Audit trail
- Final metrics

---

## ⚙️ Configuration

### Master Schema (`metadata/master_schema.yaml`)

Define your canonical schema:

```yaml
schema_name: my_schema
version: "1.0.0"
columns:
  - name: customer_id
    canonical_name: customer_id
    data_type: integer
    is_required: true
    is_key: true
    aliases:
      - cust_id
      - id
      - customer_number
    validation_rules:
      min_value: 1
```

### Mapping Tables (`metadata/mapping_tables.yaml`)

Define value mappings:

```yaml
region:
  "N": "North"
  "S": "South"
  "NORTH": "North"
  "north": "North"

satisfaction_scale:
  "1": "Very Dissatisfied"
  "2": "Dissatisfied"
  "3": "Neutral"
  "4": "Satisfied"
  "5": "Very Satisfied"
```

### Business Rules

Pass rules via CLI or programmatically:

```bash
python main.py --rules "min 100 records; satisfaction_score range 0-100; respondent_id required"
```

---

## 🔌 Plugging New Datasets

### Step 1: Place Your Data

Put your data file in `data/input/` directory. Supported formats:
- `.csv` - Comma-separated values
- `.xlsx`, `.xls` - Excel files
- `.sav` - SPSS files
- `.json` - JSON files

### Step 2: Update Master Schema (Optional)

If your data has different columns, update `metadata/master_schema.yaml`:

```yaml
columns:
  - name: your_new_column
    canonical_name: canonical_name
    data_type: string  # string, integer, float, categorical, datetime
    is_required: false
    aliases:
      - alternative_name
      - another_alias
```

### Step 3: Add Mapping Tables (Optional)

If you have categorical values that need standardization:

```yaml
your_column:
  "source_value_1": "Standard Value 1"
  "source_value_2": "Standard Value 2"
```

### Step 4: Run Pipeline

```bash
python main.py --input data/input/your_file.csv
```

The system will:
1. Auto-detect column types
2. Use LLM to infer mappings for unknown columns
3. Apply transformations based on target schema
4. Generate comprehensive reports

---

## 📊 Reports

### Final Audit Report (`reports/final_audit.html`)

Interactive HTML report containing:
- Pipeline summary with quality scores
- Agent execution results
- Data quality issues by severity
- LLM analysis and recommendations
- Complete audit trail
- Generated file list

### Validation Report (`reports/validation_report.json`)

```json
{
  "is_valid": true,
  "confidence_score": 0.92,
  "column_mappings": [...],
  "schema_drift": {
    "missing_columns": [],
    "extra_columns": ["unknown_col"],
    "drift_score": 0.05
  }
}
```

### Data Quality Report (`reports/dq_report.json`)

```json
{
  "overall_quality_score": 87.5,
  "is_acceptable": true,
  "total_issues": 5,
  "blocking_issues": [],
  "fixable_issues": [...],
  "recommendations": [...]
}
```

---

## 🧠 AI-Driven Architecture Deep Dive

### How AI Permeates Every Stage

The system is designed so that **every pipeline stage** is AI-enhanced via the knowledge bag and LLM reasoning:

```
┌─────────────────────────────────────────────────────────────────┐
│  BEFORE PIPELINE: AI Knowledge Synthesis                        │
│  • AI reads knowledge bag (past runs, patterns, mappings)       │
│  • Generates context brief for all downstream agents            │
│  • Identifies relevant past datasets and known pitfalls         │
└─────────────────────────┬───────────────────────────────────────┘
                          ▼
┌─────────────────────────────────────────────────────────────────┐
│  STAGE 1: Structural Validation                                  │
│  • Vector memory (FAISS) suggests mappings from past runs       │
│  • Rule-based matching for exact matches                        │
│  • LLM inference for ambiguous columns                          │
│  • 3-way merge: rule-based > vector memory > LLM               │
│  • Auto-learns: stores successful mappings in vector memory     │
└─────────────────────────┬───────────────────────────────────────┘
                          ▼
┌─────────────────────────────────────────────────────────────────┐
│  DECISION POINT: AI Supervisor                                   │
│  • LLM evaluates results + knowledge bag history                │
│  • Considers past dataset patterns and common issues            │
│  • Makes proceed/retry/abort decision with AI reasoning         │
│  • Stores new insight in knowledge bag                          │
└─────────────────────────┬───────────────────────────────────────┘
                          ▼
┌─────────────────────────────────────────────────────────────────┐
│  STAGE 2: Data Quality (+ Agentic Cleaning Loop)                │
│  • Statistical analysis + LLM anomaly explanation               │
│  • Agentic loop: LLM generates code → execute → re-evaluate    │
│  • Learns format fixes (e.g., date separators) for reuse       │
│  • Knowledge bag provides learned imputation strategies         │
└─────────────────────────┬───────────────────────────────────────┘
                          ▼
┌─────────────────────────────────────────────────────────────────┐
│  STAGE 3: Harmonization                                          │
│  • AI suggests harmonization options from knowledge bag         │
│  • LLM-driven transformation suggestions                       │
│  • Applies learned format fixes from past runs                  │
└─────────────────────────┬───────────────────────────────────────┘
                          ▼
┌─────────────────────────────────────────────────────────────────┐
│  AFTER PIPELINE: AI Reflection                                   │
│  • AI reviews what went well / what could improve               │
│  • Extracts new patterns for future datasets                    │
│  • Updates knowledge bag with new mappings & quality rules      │
│  • Stores run assessment and summary                            │
└─────────────────────────────────────────────────────────────────┘
```

### Knowledge Bag v2.0 — The System's Memory

The knowledge bag (`metadata/knowledge_bag.yaml`) is a self-updating memory that grows smarter with every run:

| Field | Description | AI-Driven? |
|-------|-------------|-----------|
| `datasets` | History of all datasets processed | No (auto) |
| `learned_mappings` | Column mappings that worked (from runs + AI reflection) | Yes |
| `schema_diffs` | Schema differences between datasets | No (auto) |
| `learned_format_fixes` | Format fixes (e.g., date separators) learned by AI | Yes |
| `imputation_overrides` | Approved imputation strategies per column | Yes |
| `ai_insights` | Post-run AI reflections and supervisor insights | Yes |
| `ai_quality_rules` | Validation rules discovered by AI | Yes |
| `ai_context_briefs` | Pre-run context briefs generated by AI | Yes |
| `run_history` | Summary of all pipeline runs (trend analysis) | No (auto) |

### AI Supporting File Generation

Instead of manually creating master schemas, mapping tables, and validation rules, the system can **auto-generate all supporting files using AI**:

```python
from utils.ai_file_generator import ai_generate_all_supporting_files

# AI generates everything from raw data + knowledge bag
files = ai_generate_all_supporting_files(df)
# files = {"master_schema": Path, "mapping_table": Path, "validation_rules": Path}
```

The AI considers:
- Raw data value distributions (sent as statistics, never raw rows)
- Knowledge bag patterns from past runs
- Existing schemas/mappings (if upgrading)

### LLM Capabilities (12+)

| # | Capability | When Used |
|---|-----------|-----------|
| 1 | Column mapping inference | Ambiguous column matching |
| 2 | Anomaly explanation | Data quality issues |
| 3 | Ambiguity resolution | Multiple candidate targets |
| 4 | Data quality analysis | Comprehensive quality review |
| 5 | Schema inference | Unknown columns |
| 6 | Transformation suggestion | Complex type conversions |
| 7 | Agentic code generation | Data cleaning loop |
| 8 | **AI supervisor decision** | Go/no-go with knowledge context |
| 9 | **AI post-run reflection** | Extract learnings after each run |
| 10 | **AI master schema generation** | Generate schema from data |
| 11 | **AI mapping table generation** | Generate value mappings from data |
| 12 | **AI validation rule generation** | Generate rules from data patterns |
| 13 | **AI knowledge synthesis** | Pre-run context brief |
| 14 | **AI data narrator** | Natural language data profiles |
| 15 | **AI failure diagnosis** | Root cause analysis + recovery |

---

## 🎯 Stretch Goals

### Vector Memory (FAISS)

Auto-learning from previous harmonization runs:

```python
from utils.vector_memory import get_auto_learning_mapper

mapper = get_auto_learning_mapper()

# Learn from successful mappings
mapper.learn_from_mappings(successful_mappings)

# Get suggestions for new columns
suggestions = mapper.suggest_mappings(source_columns)
```

### Streamlit UI

Run the interactive web interface:

```bash
streamlit run app.py
```

Features:
- Drag-and-drop file upload
- Real-time processing with progress
- Interactive results dashboard
- Report preview and download
- Audit trail visualization

---

## 🔧 Troubleshooting

### Common Issues

**1. API Key Not Set**
```
ERROR: AZURE_OPENAI_API_KEY environment variable is not set!
```
Solution: Set the environment variable or create `.env` file.

**2. No Input Files Found**
```
No input files found. Please place a data file in data/input/
```
Solution: Place your data file in the `data/input/` directory or use `--input` flag.

**3. SPSS Files Not Loading**
```
pyreadstat not installed. SPSS file support disabled.
```
Solution: `pip install pyreadstat`

**4. Vector Memory Disabled**
```
Vector memory dependencies not available
```
Solution: `pip install faiss-cpu sentence-transformers`

### Debug Mode

For detailed logging:

```bash
python main.py --verbose
```

Check logs in `logs/harmonization.log`

---

## 📁 Project Structure

```
Hackathon/
├── main.py                    # CLI entry point
├── app.py                     # Streamlit UI
├── config.py                  # Configuration settings
├── requirements.txt           # Dependencies
├── README.md                  # This file
│
├── agents/                    # Agent implementations
│   ├── __init__.py
│   ├── base_agent.py          # Abstract base class
│   ├── llm_reasoning_agent.py # Shared LLM utility
│   ├── structural_validation_agent.py
│   ├── data_quality_agent.py
│   ├── harmonization_agent.py
│   └── supervisor_agent.py
│
├── models/                    # Pydantic schemas
│   ├── __init__.py
│   └── schemas.py
│
├── utils/                     # Utility modules
│   ├── __init__.py
│   ├── logger.py
│   ├── file_handlers.py
│   ├── report_generator.py
│   ├── knowledge_bag.py       # Self-learning knowledge bag v2.0
│   ├── agentic_loop.py        # LLM-driven data cleaning loop
│   ├── ai_file_generator.py   # AI-driven supporting file generation (NEW)
│   └── vector_memory.py       # FAISS semantic search integration
│
├── metadata/                  # Schema and mappings
│   ├── master_schema.yaml
│   └── mapping_tables.yaml
│
├── data/
│   ├── input/                 # Input data files
│   └── output/                # Harmonized outputs
│
├── reports/                   # Generated reports
│
└── logs/                      # Log files
```

---

## 📜 License

MIT License — Built for Kantar Hackathon 2026

---

## 🙏 Acknowledgments

- Azure OpenAI for GPT-5.2 capabilities
- FAISS for efficient vector similarity search
- Streamlit for the interactive UI framework

---

**Built with ❤️ using Agentic AI principles**


