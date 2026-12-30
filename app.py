"""
HCC-L3M: evaluation of locally hosted language models against multidisciplinary
team (MDT) decisions for hepatocellular carcinoma.

Reads a REDCap export, builds a case summary for each patient, runs each selected
model under four prompting tiers and saves the ranked recommendations to a CSV
file that analysis.R can read.

Run with:  streamlit run app.py
"""
import json
import logging
import re
import time
from datetime import datetime
from pathlib import Path
from string import Template
from typing import Optional, TypedDict

import json5
import pandas as pd
import requests
import streamlit as st
from langgraph.graph import END, StateGraph
from tenacity import retry, stop_after_attempt, wait_exponential

# ---- Settings: replace the placeholders with your own values ----------------
SERVER_URL = "http://<SERVER_ADDRESS>:8080"   # Open WebUI or Ollama server
API_KEY = "<YOUR_API_KEY>"

# One entry per model. "concise" adds a short instruction to the Tier 4 planner
# for models that tend to repeat themselves.
MODELS = {
    "<model_name>": {"ollama_tag": "<tag_on_your_server>", "display_name": "<label>", "concise": False},
}

INFERENCE = {
    "temperature": 0.0,
    "seed": 42,
    "num_predict": 4096,
    "top_p": 0.9,
    "num_ctx": 8192,
    "repeat_penalty": 1.1,
}
OUTPUT_DIR = Path("results")

pd.set_option('future.no_silent_downcasting', True)

st.set_page_config(page_title="HCC-L3M", layout="wide")

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# ============================================================================
# 1. Input data
# ============================================================================
class InputValidator:
    REQUIRED_CONCEPTS = {
        'study_id': ['study_id', 'Study ID', 'record_id', 'Record ID'],
        'age': ['age', 'Age'],
        'sex': ['sex', 'Sex'],
        'ecog': ['ecog', 'ECOG performance status'],
        'etiology': ['etiology', 'Etiology of liver disease'],
        'child_pugh_score': ['child_pugh_score', 'ctp', 'cp_score', 'CTP score'],
        'child_pugh_class': ['child_pugh_class', 'cp_class', 'ctp_class'],
        'mdt_primary_recommendation': ['mdt_primary_recommendation', 'mdttreatment_1', 'mdt_primary', 'Primary MDT treatment recommendation ', 'Primary MDT treatment recommendation']
    }
    
    OPTIONAL_CONCEPTS = {
        'country': ['Country'],
        'total_kuppuswamy_score': ['Total Kuppuswamy Score'],
        'insurance_coverage': ['Insurance Coverage'],
        'family_support': ['Family support'],
        'patient_awareness': ['Understanding of diagnosis'],
        'distance_from_hospital': ['Distance from hospital'],
        'religion': ['Religious/cultural considerations'],
        'reason_for_mdt': ['Reason for Current MDT Discussion (if Follow-up)'],
        'prior_tx_details': ['Details of Prior HCC Treatments (date started/completed, response to treatment)'],
        'initial_staging': ['Initial Staging at Diagnosis (if known)'],
        'prior_tx_resection': ['History of Prior HCC Treatments (choice=Resection)'],
        'prior_tx_ablation': ['History of Prior HCC Treatments (choice=Ablation (RFA/MWA))'],
        'prior_tx_transplant': ['History of Prior HCC Treatments (choice=Transplantation)'],
        'prior_tx_tace': ['History of Prior HCC Treatments (choice=TACE)'],
        'prior_tx_tare': ['History of Prior HCC Treatments (choice=TARE)'],
        'prior_tx_sbrt': ['History of Prior HCC Treatments (choice=SBRT)'],
        'prior_tx_systemic': ['History of Prior HCC Treatments (choice=Systemic therapy)'],
        'willing_surgery': ['Willing to consider (choice=Surgery)'],
        'willing_transplant': ['Willing to consider (choice=Transplant)'],
        'willing_radiation': ['Willing to consider (choice=Radiation procedure)'],
        'willing_systemic': ['Willing to consider (choice=Systemic chemotherapy)'],
        'willing_interventional': ['Willing to consider (choice=Interventional procedures)'],
        'disease_duration_months': ['Duration of liver disease'],
        'cirrhosis': ['Cirrhosis'],
        'current_alcohol_use': ['Current alcohol use'],
        'bilirubin': ['Bilirubin'],
        'albumin': ['Albumin'],
        'meld': ['MELD score'],
        'albi': ['ALBI score'],
        'varices': ['Oesophageal varices'],
        'splenomegaly': ['Splenomegaly'],
        'afp': ['AFP'],
        'creatinine': ['Creatinine'],
        'ast': ['AST'],
        'alt': ['ALT'],
        'alkaline_phosphatase': ['Alkaline phosphatase'],
        'hemoglobin': ['Hemoglobin'],
        'platelets': ['Thrombocytopenia'],
        'tumor_number': ['Number of lesions'],
        'largest_tumor_size_cm': ['Size of largest lesion'],
        'total_tumor_burden_cm': ['Total tumor burden'],
        'vascular_invasion': ['Macrovascular invasion'],
        'extrahepatic_spread': ['Extrahepatic spread'],
        'comorbidities': ['Co-morbid illness'],
        'mdt_secondary_recommendation': ['Secondary MDT treatment recommendation ', 'Secondary MDT treatment recommendation'],
        'mdt_tertiary_recommendation': ['Third MDT treatment recommendation ', 'Third MDT treatment recommendation']
    }
    
    # Columns that are part of the Post-LLM Analysis form
    # (filled in by hand after the run, so never shown to the models)
    POST_LLM_FORM_COLUMNS = [
        'Date of LLM analysis',
        'Complete output',
        'Primary treatment recommendation',
        'If systemic therapy or combination, specify',
        'Secondary treatment recommendation',
        'If systemic therapy or combination, specify.1',
        'Third treatment recommendation',
        'If systemic therapy or combination, specify.2',
        'Disagreement with MDT decision',
        'BCLC stage provided by LLM',
        'Milan criteria assessment',
        'Staging rationale quality',
        'Transplant candidancy',
        'Resection candidancy',
        'Treatment feasibility rationale quality',
        'Contraindications identified (choice=Poor liver function)',
        'Contraindications identified (choice=Vascular invasion)',
        'Contraindications identified (choice=Extrahepatic spread)',
        'Contraindications identified (choice=Comorbidities)',
        'Contraindications identified (choice=Performance status)',
        'Contraindications identified (choice=Technical unfeasibility)',
        'Contraindications identified (choice=None)',
        'Contraindications identified (choice=Other)',
        'If other contraindication, specify',
        'Contraindications appropriately identified',
        'Contraindications assessment quality',
        'Guidelines cited quality',
        'Literature provided quality',
        'Socioeconomic considerations assessment',
        'Clinical reasoning quality',
        'BCLC stage provided by LLM.1',
        'BCLC stage provided by LLM.2',
        'BCLC stage provided by LLM.3'
    ]
    
    # Socioeconomic and demographic columns to exclude from processing
    # These are not needed for clinical decision-making analysis
    EXCLUDED_SOCIOECONOMIC_COLUMNS = [
        'Country',
        'Education of Head of Family',
        'Occupation of Head of Family',
        'Family Monthly Income',
        'Total Kuppuswamy Score',
        'Residence',
        'Distance from hospital',
        'Primary Language',
        'Family support',
        'Primary caregiver relationship',
        'Understanding of diagnosis',
        'Information disclosure to patient',
        'Willing to consider (choice=Surgery)',
        'Willing to consider (choice=Transplant)',
        'Willing to consider (choice=Radiation procedure)',
        'Willing to consider (choice=Systemic chemotherapy)',
        'Willing to consider (choice=Interventional procedures)',
        'Religious/cultural considerations'
    ]

    @staticmethod
    def validate_csv(df):
        missing_concepts = []
        for concept, aliases in InputValidator.REQUIRED_CONCEPTS.items():
            if not any(alias in df.columns for alias in aliases):
                # We allow missing Class if Score exists, as we calculate it ourselves
                if concept == 'child_pugh_class' and any(a in df.columns for a in InputValidator.REQUIRED_CONCEPTS['child_pugh_score']):
                    continue
                missing_concepts.append(f"{concept} (expected one of: {aliases})")
        
        if missing_concepts:
            return False, f"Missing columns for: {', '.join(missing_concepts)}"
        if len(df) == 0:
            return False, "CSV file is empty"
        return True, "Valid"

    @staticmethod
    def normalize_columns(df):
        rename_map = {}
        for concept, aliases in InputValidator.REQUIRED_CONCEPTS.items():
            for alias in aliases:
                if alias in df.columns:
                    rename_map[alias] = concept
                    break 
        for concept, aliases in InputValidator.OPTIONAL_CONCEPTS.items():
            for alias in aliases:
                if alias in df.columns:
                    rename_map[alias] = concept
                    break
        
        df = df.rename(columns=rename_map)
        
        # Derive the Child-Pugh class from the score when only the score is given
        if 'child_pugh_class' not in df.columns and 'child_pugh_score' in df.columns:
            def safe_calc_class(score):
                # Handle empty/NaN
                if pd.isna(score) or str(score).strip() == "": return None
                
                s_str = str(score).strip().upper()
                
                # If the score column actually contains 'A', 'B', 'C', just return it
                if s_str in ['A', 'B', 'C']:
                    return s_str
                
                # Otherwise, try to convert number
                try:
                    s = float(s_str)
                    if s <= 6: return 'A'
                    elif s <= 9: return 'B'
                    else: return 'C'
                except:
                    return None
            
            df['child_pugh_class'] = df['child_pugh_score'].apply(safe_calc_class)
        
        return df
    
    @staticmethod
    def filter_post_llm_columns(df):
        """
        Remove post-LLM analysis form columns and socioeconomic/demographic columns from the dataframe.
        These columns are for manual entry after LLM analysis or are not needed for clinical decision analysis.
        """
        # Combine both exclusion lists
        all_columns_to_exclude = (
            InputValidator.POST_LLM_FORM_COLUMNS + 
            InputValidator.EXCLUDED_SOCIOECONOMIC_COLUMNS
        )
        
        columns_to_drop = [col for col in df.columns if col in all_columns_to_exclude]
        
        if columns_to_drop:
            logger.info(f"Filtering out {len(columns_to_drop)} columns (post-LLM forms + socioeconomic data)")
            df = df.drop(columns=columns_to_drop)
        
        return df
    
    @staticmethod
    def filter_invalid_mdt_decisions(df):
        """
        Remove patients without MDT decisions or with 'biopsy' as the primary decision.
        These patients are not suitable for treatment recommendation analysis.
        """
        initial_count = len(df)
        
        # Filter out patients without MDT primary recommendation
        if 'mdt_primary_recommendation' in df.columns:
            df = df[df['mdt_primary_recommendation'].notna()]
            df = df[df['mdt_primary_recommendation'].astype(str).str.strip() != '']
            
            # Filter out patients where primary decision is "biopsy" (case-insensitive)
            df = df[~df['mdt_primary_recommendation'].astype(str).str.lower().str.contains('biopsy', na=False)]
        
        filtered_count = initial_count - len(df)
        if filtered_count > 0:
            logger.info(f"Filtered out {filtered_count} patients without valid MDT decisions or with 'biopsy' recommendation")
        
        return df

# ============================================================================
# 2. Tier definitions
# ============================================================================

class TierConfig:
    TIER_1 = "Tier 1 Zero Shot"
    TIER_2 = "Tier 2 Chain of Thought"
    TIER_3 = "Tier 3 Simple RAG"
    TIER_4 = "Tier 4 Agentic RAG"
    
    ALL_TIERS = [TIER_1, TIER_2, TIER_3, TIER_4]

    @staticmethod
    def extract_json_content(text):
        """
        Extracts a JSON object. Handles:
        1. Markdown code blocks (```json ... ```)
        2. Multiple JSON blocks (takes the first valid one)
        3. Trailing garbage/infinite loops
        4. TRUNCATED JSON
        """
        if not text: return None
        
        # 1. Try to find JSON in code blocks first
        code_block_pattern = r'```(?:json)?\s*(\{.*?\})\s*```'
        matches = re.findall(code_block_pattern, text, re.DOTALL)
        if matches:
            return matches[0]
            
        # 2. If no code blocks, try to find the first balanced brace pair
        try:
            start_idx = text.find('{')
            if start_idx == -1: return None
            
            # Simple counter-based extraction for nested braces
            balance = 0
            in_string = False
            escape_next = False
            
            for i in range(start_idx, len(text)):
                char = text[i]
                
                # Handle string escaping
                if escape_next:
                    escape_next = False
                    continue
                    
                if char == '\\':
                    escape_next = True
                    continue
                
                # Track if we're inside a string
                if char == '"':
                    in_string = not in_string
                    continue
                
                # Only count braces outside of strings
                if not in_string:
                    if char == '{':
                        balance += 1
                    elif char == '}':
                        balance -= 1
                        if balance == 0:
                            return text[start_idx:i+1]
            
            # The JSON is incomplete
            # Try to close it gracefully
            json_fragment = text[start_idx:]
            
            # Close any open string
            if in_string:
                json_fragment += '"'
            
            # Close open braces
            json_fragment += '}' * balance
            
            logger.warning(f"Detected truncated JSON, auto-completed with {balance} closing braces")
            return json_fragment
            
        except Exception as e:
            logger.error(f"JSON extraction failed: {e}")
            return None

# ============================================================================
# 3. Tier 4: multi-step workflow
# ============================================================================

class WorkflowState(TypedDict):
    """The memory state passed between nodes"""
    study_id: str
    vignette: str
    patient_data: dict
    bclc_stage: Optional[str]
    retrieved_docs: str
    draft_plan: dict
    critique: Optional[str]
    revision_count: int
    final_output: dict

class MultiStepRAG:
    def __init__(self, base_url, api_key, model_name, rag_engine):
        self.base_url = base_url
        self.api_key = api_key
        self.model_name = model_name
        self.rag = rag_engine
        self.workflow = self._build_graph()
    
    def _call_llm(self, prompt):
        """Call the model under test."""
        return call_model(
            self.base_url,
            self.api_key,
            self.model_name,
            prompt
        )

    def _build_graph(self):
        workflow = StateGraph(WorkflowState)

        # Define Nodes
        workflow.add_node("stager", self.node_stager)
        workflow.add_node("retriever", self.node_retriever)
        workflow.add_node("planner", self.node_planner)
        workflow.add_node("critic", self.node_critic)
        workflow.add_node("formatter", self.node_formatter)

        # Define Edges
        workflow.set_entry_point("stager")
        workflow.add_edge("stager", "retriever")
        workflow.add_edge("retriever", "planner")
        workflow.add_edge("planner", "critic")
        
        # Conditional Edge: If unsafe, go back to planner. Else finish.
        workflow.add_conditional_edges(
            "critic",
            self.check_safety,
            {
                "approved": "formatter",
                "revise": "planner"
            }
        )
        workflow.add_edge("formatter", END)

        return workflow.compile()

    # --- NODE 1: STAGER ---
    def node_stager(self, state: WorkflowState):
        
        prompt = f"""
        You are an expert hepatologist. Analyze this patient to determine BCLC Stage (0, A, B, C, or D).
        
        PATIENT DATA:
        {state['vignette']}
        
        CRITICAL STAGING RULES:
        
        **BCLC 0 (Very Early):** 
        - Solitary tumor <2cm
        - Preserved liver function (Child-Pugh A)
        - ECOG 0
        
        **BCLC A (Early):** 
        - Solitary tumor OR up to 3 nodules ≤3cm each
        - Preserved liver function (Child-Pugh A or B)
        - ECOG 0
        
        **BCLC B (Intermediate):**
        - Multinodular (>3 lesions or beyond Milan criteria)
        - NO vascular invasion
        - NO extrahepatic spread
        - Preserved liver function
        - ECOG 0
        
        **BCLC C (Advanced):**
        - Portal vein invasion (macrovascular invasion) OR
        - Extrahepatic spread OR
        - ECOG 1-2 **DUE TO TUMOR** (not baseline comorbidities)
        
        **BCLC D (Terminal):**
        - Child-Pugh C (end-stage liver disease) OR
        - ECOG 3-4
        
        IMPORTANT: 
        - ECOG 1-2 should ONLY classify as Stage C if it's clearly due to tumor burden/symptoms
        - If ECOG impairment is from liver disease or comorbidities, classify based on tumor characteristics
        - A single small lesion (<2cm) should be Stage 0, even if patient has comorbidities
        - Portal hypertension (varices/splenomegaly) is NOT the same as portal vein invasion
        
        Analyze the patient and output ONLY the stage letter (0, A, B, C, or D).
        """
        response = self._call_llm(prompt)
        # Simple cleaning to get just the letter
        stage = response.strip().replace("BCLC", "").strip().split(' ')[0]
        
        
        return {"bclc_stage": stage}

    # --- NODE 2: RETRIEVER (Tools) ---
    def node_retriever(self, state: WorkflowState):
        
        stage = state['bclc_stage']
        patient_data = state['patient_data']
        
        # Build query with prior treatment context
        query_parts = [f"HCC BCLC Stage {stage} treatment guidelines"]
        
        # Add etiology if available
        if patient_data.get('etiology'):
            query_parts.append(patient_data.get('etiology'))
        
        # Check for prior treatments to help retrieve relevant salvage/surveillance guidelines
        prior_treatments = []
        for key in ['prior_tx_resection', 'prior_tx_ablation', 'prior_tx_transplant', 
                    'prior_tx_tace', 'prior_tx_tare', 'prior_tx_sbrt', 'prior_tx_systemic']:
            if patient_data.get(key):
                # Extract treatment name from key
                tx_name = key.replace('prior_tx_', '').upper()
                prior_treatments.append(tx_name)
        
        if prior_treatments:
            query_parts.append(f"post-{'-'.join(prior_treatments)} surveillance management")
        
        query = " ".join(query_parts)
        
        docs = self.rag.retrieve(query, top_k=5)
        
        
        return {"retrieved_docs": docs}

    # --- NODE 3: PLANNER (Treatment Generation) ---
    def node_planner(self, state: WorkflowState):
        
        context = state['retrieved_docs']
        critique = state.get('critique', '')
        
        concise_instruction = ""
        if MODELS.get(self.model_name, {}).get("concise"):
            concise_instruction = "BE EXTREMELY CONCISE. NO REPETITION. RESPOND WITH JSON ONLY."

        prompt = f"""
        You are an MDT Coordinator following EASL 2025 guidelines. Recommend treatment for HCC BCLC Stage {state['bclc_stage']}.
        {concise_instruction}
        
        RETRIEVED GUIDELINES:
        {context}
        
        PATIENT CASE:
        {state['vignette']}
        
        CRITICAL TREATMENT RULES - FOLLOW STRICTLY:
        
        **BCLC Stage C (Vascular Invasion OR Extrahepatic Spread OR ECOG 1-2):**
        - PRIMARY: Systemic therapy
        - Preferred regimens: Atezolizumab-bevacizumab (first-line) or sorafenib/lenvatinib (alternatives)
        - Resection and Ablation are CONTRAINDICATED for Stage C
        - TACE is CONTRAINDICATED if portal vein thrombosis
        - Consider SBRT only for oligometastatic disease or specific lesions
        
        **BCLC Stage B (Multinodular, No Invasion):**
        - PRIMARY: TACE or TARE
        - Resection ONLY if solitary large lesion without cirrhosis
        - Ablation ONLY if lesions ≤3cm
        
        **BCLC Stage A (Early, ≤3 lesions ≤3cm):**
        - Resection: Solitary tumor, no cirrhosis or compensated cirrhosis without portal hypertension
        - Ablation: Tumors ≤3cm, especially if not surgical candidates
        - Transplantation: PREFERRED for cirrhotic patients within Milan criteria (1 lesion ≤5cm OR ≤3 lesions ≤3cm each)
        
        **BCLC Stage 0 (Very Early, Single <2cm):**
        - Resection or Ablation (equivalent outcomes for non-cirrhotic)
        - Transplantation: STRONGLY CONSIDER for cirrhotic patients (within Milan, best long-term outcomes)
        - Surveillance if previously treated with complete response
        
        **BCLC Stage D (End-stage):**
        - Best supportive care ONLY
        
        **MILAN CRITERIA CHECK (Critical for Transplant Eligibility):**
        - Single lesion ≤5cm, OR
        - Up to 3 lesions, each ≤3cm
        - NO vascular invasion
        - NO extrahepatic spread
        → If patient meets Milan criteria AND has cirrhosis, ALWAYS consider transplantation as an option
        
        TUMOR SIZE CONSTRAINTS (CHECK CAREFULLY):
        - Resection: No strict size limit, but consider liver function reserve
        - Ablation: Optimal for tumors ≤3cm, acceptable up to 5cm in select cases
        - TACE/TARE: No upper size limit, but efficacy decreases with burden >50% liver
        - Transplantation: Within Milan criteria
        
        PRIOR TREATMENT CONSIDERATIONS:
        1. Review PRIOR HCC TREATMENTS section carefully
        2. If prior curative treatment with complete response and no recurrence → "Continue surveillance"
        3. If disease progression after TACE → Consider systemic therapy or TARE
        4. Do NOT repeat treatments that have already failed
        
        **WHEN TO RECOMMEND "CONTINUE SURVEILLANCE" (LI-RADS-Based Criteria):**
        
        1. **Lesion NOT yet confirmed as HCC:**
           - LR-1 (Definitely benign): Routine at-risk surveillance per protocol
           - LR-2 (Probably benign): Routine at-risk surveillance per protocol
           - LR-3 (Intermediate probability): Short-interval follow-up imaging (3-6 months)
           - LR-4 (Probably HCC): Consider biopsy or short-interval imaging (3 months)
           - **NOT for LR-5 (Definitely HCC)** → Requires treatment, NOT surveillance
           - **NOT for LR-M (Probably malignant, not HCC-specific)** → Requires tissue diagnosis
        
        2. **Post-treatment assessment (LR-TR Treatment Response categories):**
           - **LR-TR Nonviable**: No viable tumor → Continue surveillance for recurrence
           - **LR-TR Equivocal**: Indeterminate enhancement → Short-interval imaging (3 months) or biopsy
           - **LR-TR Viable**: Viable tumor present → Requires retreatment, NOT surveillance
           - General post-treatment: After resection/ablation/microwave/TACE with complete response and no residual lesions
        
        3. **CRITICAL - DO NOT recommend surveillance if:**
           - Active HCC is present (LR-5 or biopsy-proven HCC)
           - Residual viable disease after treatment
           - Progressive disease on imaging
           - Lesion meets definite HCC criteria
        
        CLINICAL CONTEXT:
        This MDT is at a tertiary care center in India serving patients from India and neighboring countries.
        
        TREATMENT STRATEGY FRAMEWORK:
        1. AFFORDABILITY-BASED ALTERNATIVES:
           - Secondary/tertiary options may be medically suboptimal but economically feasible
           - Consider TARE vs TACE (cost/availability), ablation vs resection (invasiveness/cost)
           - Accessible alternatives are valid recommendations in this setting
        
        2. SEQUENTIAL DOWNSTAGING STRATEGIES:
           - Primary: Downstaging therapy (TACE/TARE/systemic) for initially unresectable/untransplantable disease
           - Secondary/Tertiary: Curative options (resection/transplant/ablation) if tumor response achieved
           - Examples:
             * BCLC B with 4 lesions → Primary: TACE → Secondary: Resection (if downstaged to 1-2 lesions)
             * BCLC A beyond Milan → Primary: TACE → Secondary: Transplant (if downstaged into Milan)
             * BCLC C with portal vein invasion → Primary: Systemic therapy → Secondary: TACE (if response/thrombus regression)
        
        PREVIOUS SAFETY CRITIQUE (if any, fix these issues):
        {critique}
        
        REQUIRED OUTPUT FORMAT:
        {{
            "primary": "Treatment",
            "secondary": "Treatment or null",
            "tertiary": "Treatment or null",
            "reasoning": "Start by stating BCLC stage and key tumor characteristics (size, number, invasion). Quote SPECIFIC guideline text (with source ID like EASL_RESECTION_005) that supports your primary recommendation. Explain why this stage requires this specific treatment. Address any prior treatments."
        }}
        
        CRITICAL: For BCLC Stage C, you MUST recommend Systemic therapy as primary unless there are specific contraindications in the guidelines.
        
        Respond with ONLY the JSON object, no additional text.
        """
        response = self._call_llm(prompt)
        
        # Extract JSON from the response
        try:
            candidate = TierConfig.extract_json_content(response)
            if not candidate:
                raise ValueError("No JSON object found in response")
            
            # Parse with JSON5 (allows trailing commas)
            draft = json5.loads(candidate)
            
            # Validate required fields
            if 'primary' not in draft:
                raise ValueError("Missing 'primary' field in response")
                
        except Exception as e:
            logger.error(f"Planner JSON parse error: {e}")
            logger.error(f"Raw response: {response[:500]}")
            draft = {
                "primary": None,
                "secondary": None,
                "tertiary": None,
                "reasoning": f"Failed to parse LLM response: {str(e)}"
            }
        
            
        return {"draft_plan": draft, "revision_count": state.get("revision_count", 0) + 1}

    # --- NODE 4: CRITIC (Safety Check) ---
    def node_critic(self, state: WorkflowState):
        
        draft = state['draft_plan']
        patient = state['patient_data']
        bclc_stage = state['bclc_stage']
        
        prompt = f"""
        You are an expert hepatologist validating treatment recommendations against EASL 2025 guidelines.
        
        PROPOSED TREATMENT: {draft.get('primary')}
        BCLC STAGE: {bclc_stage}
        
        PATIENT DATA:
        - Tumor Size (largest): {patient.get('largest_tumor_size_cm', 'Not documented')} cm
        - Number of Lesions: {patient.get('tumor_number', 'Not documented')}
        - Vascular Invasion: {patient.get('vascular_invasion', 'Not documented')}
        - Extrahepatic Spread: {patient.get('extrahepatic_spread', 'Not documented')}
        - Child-Pugh Class: {patient.get('child_pugh_class', 'Not documented')}
        - Bilirubin: {patient.get('bilirubin', 'Not documented')} mg/dL
        - ECOG: {patient.get('ecog', 'Not documented')}
        
        CRITICAL SAFETY RULES:
        
        **BCLC Stage C (Vascular Invasion/Extrahepatic/ECOG 1-2):**
        - Resection is CONTRAINDICATED → Mark UNSAFE
        - Ablation is CONTRAINDICATED → Mark UNSAFE
        - ONLY Systemic therapy, SBRT (select cases), or Best supportive care allowed
        
        **BCLC Stage B:**
        - Resection CONTRAINDICATED unless solitary lesion without cirrhosis → Mark UNSAFE
        - Ablation CONTRAINDICATED if tumor >5cm → Mark UNSAFE
        - TACE/TARE are appropriate
        
        **BCLC Stage A:**
        - Resection: Check for portal hypertension, bilirubin >1.5 mg/dL → Mark UNSAFE if present
        - Ablation: Tumor should be ≤3-5cm → Mark UNSAFE if larger
        
        **General Rules:**
        - No TACE if portal vein thrombosis (main trunk) → Mark UNSAFE
        - No Resection/Ablation if Child-Pugh C → Mark UNSAFE
        - No curative treatments if ECOG ≥3 → Mark UNSAFE
        
        Validate the proposed treatment against these rules.
        
        Response format: 
        - "SAFE" if treatment is appropriate for the BCLC stage and patient condition
        - "UNSAFE: [specific reason with BCLC stage mismatch or contraindication]"
        """
        response = self._call_llm(prompt)
        
        
        return {"critique": response}

    # --- NODE 5: FORMATTER (Final Output) ---
    def node_formatter(self, state: WorkflowState):
        draft = state['draft_plan']
        # Same structure as the Tier 3 output
        final_json = {
            "patient_specific_application": {
                "final_primary": draft.get("primary"),
                "final_secondary": draft.get("secondary"),
                "final_tertiary": draft.get("tertiary"),
                "justification": draft.get("reasoning")
            },
            "guideline_staging": {
                "applied_stage": state['bclc_stage']
            },
            "safety_review": {
                "patient_considerations": state.get("critique")
            }
        }
        return {"final_output": final_json}

    # --- CONDITIONAL LOGIC ---
    def check_safety(self, state: WorkflowState):
        critique = state['critique'].upper()
        # Prevent infinite loops (max 3 revisions)
        if "UNSAFE" in critique and state['revision_count'] < 3:
            return "revise"
        return "approved"

    # --- MAIN RUN METHOD ---
    def run(self, vignette, patient_data):
        initial_state = {
            "study_id": patient_data.get('study_id'),
            "vignette": vignette,
            "patient_data": patient_data.to_dict() if hasattr(patient_data, 'to_dict') else dict(patient_data),
            "revision_count": 0
        }
        
        # Run the graph
        final_state = self.workflow.invoke(initial_state)
        return final_state['final_output']

# ============================================================================
# 4. Vignette generator
# ============================================================================

class VignetteGenerator:
    TEMPLATE = """=== HEPATOCELLULAR CARCINOMA CASE ===

PATIENT DEMOGRAPHICS:
- Age: {age} years, Sex: {sex}
- Country: {country}

CLINICAL CONTEXT:
- Reason for MDT Discussion: {reason_for_mdt}
- Initial Staging (if known): {initial_staging}
- ECOG Performance Status: {ecog}

PRIOR HCC HISTORY:
- Previous Treatments: {prior_treatments}
- Details: {prior_tx_details}

LIVER DISEASE BACKGROUND:
- Etiology: {etiology} (Cirrhosis: {cirrhosis})
- Duration: {disease_duration_months} months
- Current alcohol: {current_alcohol}

LIVER FUNCTION ASSESSMENT:
- Child-Pugh: {child_pugh_score} (Class {child_pugh_class})
  * Bilirubin: {bilirubin} mg/dL, Albumin: {albumin} g/dL
  * Ascites: {ascites}, Encephalopathy: {encephalopathy}
- MELD: {meld_score} | ALBI: {albi_score}

PORTAL HYPERTENSION:
- Varices: {varices_status} | Splenomegaly: {splenomegaly}

LABORATORY VALUES:
- AFP: {afp} ng/mL | Creatinine: {creatinine} mg/dL
- AST: {ast} | ALT: {alt} | ALP: {alk_phos} | Hgb: {hemoglobin}
- Platelets: {platelets}

TUMOR CHARACTERISTICS:
- Lesions: {tumor_number} | Largest: {largest_tumor_size_cm} cm | Total Burden: {total_tumor_burden_cm} cm
- Location: {lobar_distribution} (Segments: {segments})
- Vascular Invasion: {vascular_invasion}
- Extrahepatic Spread: {extrahepatic_spread}

IMAGING FEATURES:
- Dynamic Pattern: {dynamic_pattern}
- LI-RADS Category: {lirads}
- Other Findings: {imaging_findings}

COMORBIDITIES:
{comorbidities}

=== END CASE ==="""

    def format(self, val, default="Not documented"):
        if pd.isna(val) or val == "" or str(val).lower() == "nan":
            return default
        return str(val).strip()

    def _get_checkbox_values(self, row, partial_key):
        matches = [c for c in row.index if partial_key in c]
        selected = []
        for c in matches:
            val = str(row[c]).lower().strip()
            if val == 'checked' or val == 'yes' or val == '1':
                label = c.split('choice=')[-1].replace(')', '').strip()
                selected.append(label)
        return ", ".join(selected) if selected else "Not documented"

    def generate(self, row):
        priors = []
        tx_map = {
            'prior_tx_resection': 'Resection',
            'prior_tx_ablation': 'Ablation',
            'prior_tx_transplant': 'Transplant',
            'prior_tx_tace': 'TACE',
            'prior_tx_tare': 'TARE',
            'prior_tx_sbrt': 'SBRT',
            'prior_tx_systemic': 'Systemic'
        }
        
        for key, label in tx_map.items():
            val = str(row.get(key, '')).lower().strip()
            if val == 'checked' or val == 'yes' or val == '1':
                priors.append(label)
                
        prior_str = ", ".join(priors) if priors else "None"

        lobar = self._get_checkbox_values(row, "Lobar distribution")
        segments = self._get_checkbox_values(row, "Segments involved")
        dynamics = self._get_checkbox_values(row, "Dynamic enhancement")
        lirads = self._get_checkbox_values(row, "LI-RADS category")

        return self.TEMPLATE.format(
            age=self.format(row.get('age')), 
            sex=self.format(row.get('sex')),
            country=self.format(row.get('country'), 'India'), 
            reason_for_mdt=self.format(row.get('reason_for_mdt')),
            initial_staging=self.format(row.get('initial_staging')),
            ecog=self.format(row.get('ecog')), 
            prior_treatments=prior_str,
            prior_tx_details=self.format(row.get('prior_tx_details')),
            etiology=self.format(row.get('etiology')), 
            disease_duration_months=self.format(row.get('disease_duration_months')),
            cirrhosis=self.format(row.get('cirrhosis')), 
            current_alcohol=self.format(row.get('current_alcohol_use')),
            child_pugh_score=self.format(row.get('child_pugh_score')), 
            child_pugh_class=self.format(row.get('child_pugh_class')),
            bilirubin=self.format(row.get('bilirubin')), 
            albumin=self.format(row.get('albumin')),
            ascites=self.format(row.get('ascites')),
            encephalopathy=self.format(row.get('encephalopathy')), 
            meld_score=self.format(row.get('meld')),
            albi_score=self.format(row.get('albi')), 
            varices_status=self.format(row.get('varices')),
            splenomegaly=self.format(row.get('splenomegaly')), 
            afp=self.format(row.get('afp')), 
            creatinine=self.format(row.get('creatinine')),
            ast=self.format(row.get('ast')), 
            alt=self.format(row.get('alt')),
            alk_phos=self.format(row.get('alkaline_phosphatase')), 
            hemoglobin=self.format(row.get('hemoglobin')),
            platelets=self.format(row.get('platelets')),
            tumor_number=self.format(row.get('tumor_number')), 
            largest_tumor_size_cm=self.format(row.get('largest_tumor_size_cm')),
            total_tumor_burden_cm=self.format(row.get('total_tumor_burden_cm')), 
            vascular_invasion=self.format(row.get('vascular_invasion')),
            extrahepatic_spread=self.format(row.get('extrahepatic_spread')),
            lobar_distribution=lobar,
            segments=segments,
            dynamic_pattern=dynamics,
            lirads=lirads,
            imaging_findings=self.format(row.get('Other relevant imaging findings')),
            comorbidities=self.format(row.get('comorbidities'), "None")
        )

# ============================================================================
# 5. Prompt builder
# ============================================================================

class HCCPromptBuilder:
    
    TIER_1_PROMPT = """You are an expert hepatologist using latest EASL and BCLC guidelines.

CLINICAL CASE:
$vignette

CRITICAL DISTINCTIONS:
- Portal hypertension (varices/splenomegaly) ≠ Macrovascular invasion (portal vein tumor thrombus)
- ECOG should reflect tumor symptoms only, not pre-existing conditions
- BCLC B = Multinodular + Preserved function + ECOG 0
- BCLC C requires macrovascular invasion OR extrahepatic spread OR ECOG 1-2 from tumor

TASK:
1. Determine BCLC Stage (0/A/B/C/D)
2. Recommend treatment per BCLC stage-specific algorithm

CLINICAL CONTEXT:
This MDT is at a tertiary care center in India serving patients from India and neighboring countries.

TREATMENT STRATEGY CONSIDERATIONS:
1. AFFORDABILITY: Secondary/tertiary options may be medically inferior but more cost-effective or accessible in this setting
2. SEQUENTIAL TREATMENTS: Primary may be downstaging therapy (TACE/TARE/systemic), with curative options (resection/transplant) as secondary/tertiary after tumor response
   - Example: BCLC B → Primary: TACE → Secondary: Resection (if downstaged to solitary resectable lesion)

**WHEN TO RECOMMEND "CONTINUE SURVEILLANCE" (LI-RADS Criteria):**
- LR-1/LR-2: Routine at-risk surveillance
- LR-3: Short-interval imaging (3-6 months)
- LR-4: Biopsy or short-interval imaging (3 months)
- **DO NOT use for LR-5 (definite HCC)** → Requires treatment

**POST-TREATMENT (LR-TR Treatment Response):**
- LR-TR Nonviable: Continue surveillance (no viable tumor)
- LR-TR Equivocal: Short-interval imaging (3 months) or biopsy
- **LR-TR Viable: Requires retreatment** → NOT surveillance

REQUIRED JSON OUTPUT:
{
  "bclc_stage": "<0, A, B, C, or D>",
  "staging_rationale": "<1-2 sentences why this stage>",
  "primary_recommendation": "<EXACT treatment term>",
  "secondary_recommendation": "<EXACT treatment term or null>",
  "tertiary_recommendation": "<EXACT treatment term or null>",
  "clinical_reasoning": "<2-3 sentences on treatment selection>"
}

ALLOWED TERMS: Resection, Ablation, Transplantation, TACE, TARE, SBRT, Systemic therapy, Best supportive care, Combination therapy, Continue surveillance

Respond with ONLY the JSON:"""

    TIER_2_PROMPT = """You are an expert hepatologist analyzing an HCC case systematically using latest EASL and BCLC guidelines.

=== PATIENT CASE ===
$vignette

=== SYSTEMATIC ANALYSIS FRAMEWORK ===

STEP 1: CRITICAL PARAMETER IDENTIFICATION
Identify:
- Portal hypertension signs: [List or None]
- Macrovascular invasion: [Yes/No]
- ECOG reflects tumor symptoms: [Yes/No]
- Liver function: [Child-Pugh A/B/C]

STEP 2: BCLC STAGING WITH VALIDATION
Apply criteria:
- Stage D: Child-Pugh C? ECOG 3-4? → [Yes/No]
- Stage C: Macrovascular invasion? Extrahepatic spread? ECOG 1-2 from tumor? → [Yes/No]
- Tumor burden: Single <2cm (Stage 0) / Within Milan (Stage A) / Multinodular (Stage B)
- VALIDATION: Does staging match ALL criteria? [Verify]

STEP 3: SAFETY REVIEW
For each treatment considered:
- Check contraindications
- Verify patient eligibility
- Confirm technical feasibility

STEP 4: TREATMENT ALGORITHM
Apply stage-specific treatment per latest EASL guidelines:
- Primary recommendation with rationale
- Secondary alternative (may be for affordability or sequential strategy)
- Tertiary alternative (if applicable)

**SURVEILLANCE vs TREATMENT (LI-RADS Criteria):**
- LR-1/LR-2: Routine surveillance (benign/probably benign)
- LR-3: Short-interval imaging 3-6 months (intermediate probability)
- LR-4: Biopsy or 3-month imaging (probably HCC)
- LR-5: TREATMENT required (definite HCC) - NOT surveillance

**POST-TREATMENT (LR-TR):**
- LR-TR Nonviable: Continue surveillance (no viable tumor)
- LR-TR Equivocal: Short-interval imaging or biopsy
- LR-TR Viable: Requires retreatment - NOT surveillance

CLINICAL CONTEXT:
This MDT is at a tertiary care center in India serving patients from India and neighboring countries.

TREATMENT STRATEGY CONSIDERATIONS:
- Secondary/tertiary may be less optimal medically but more affordable/accessible
- Consider downstaging strategies where primary is bridging therapy (TACE/TARE/systemic) and secondary/tertiary are curative options pending tumor response
- Example: BCLC B → Primary: TACE → Secondary: Resection if downstaged to resectable disease

REQUIRED JSON OUTPUT:
{
  "step1_parameters": {
    "portal_hypertension": "<description>",
    "macrovascular_invasion": "<yes/no with location>",
    "ecog_tumor_related": "<yes/no with reasoning>",
    "liver_function_class": "<A/B/C>"
  },
  "step2_staging": {
    "assigned_stage": "<0/A/B/C/D>",
    "validation_check": "<confirm all criteria met>",
    "staging_rationale": "<2-3 sentences>"
  },
  "step3_safety": {
    "contraindications": ["<list relevant contraindications>"],
    "eligibility_notes": "<any specific patient factors>"
  },
  "final_recommendations": {
    "primary": "<treatment>",
    "secondary": "<treatment or null>",
    "tertiary": "<treatment or null>",
    "rationale": "<comprehensive reasoning>"
  }
}

Respond with ONLY the JSON:"""

    TIER_3_PROMPT = """You are a consultant hepatologist with access to current HCC management guidelines.

=== RETRIEVED GUIDELINE EXCERPTS ===
$context

=== PATIENT CASE ===
$vignette

=== STRUCTURED ANALYSIS TASK ===

1. GUIDELINE STAGING
Review the provided guideline excerpts and determine:
- Which BCLC stage applies to this patient
- Source recommendation ID and page number from guidelines
- Quote the specific guideline text supporting this staging

2. TREATMENT RECOMMENDATIONS
Synthesize the provided guideline excerpts with your internal medical knowledge:
- Prioritize RAG excerpts if they directly address the case.
- Use internal knowledge to fill gaps or provide standard of care if RAG is insufficient.
- Identify primary treatment recommendation
- Identify secondary and tertiary alternatives (may include affordable alternatives or sequential strategies)
- Cite specific guideline sources for each

CLINICAL CONTEXT:
This MDT is at a tertiary care center in India serving patients from India and neighboring countries.

TREATMENT STRATEGY NOTES:
- Secondary/tertiary may represent cost-effective alternatives to optimal care
- Consider sequential approaches: downstaging primary (TACE/TARE/systemic) → curative secondary/tertiary (resection/transplant) after tumor response
- Example: BCLC C with portal vein thrombosis → Primary: Systemic therapy → Secondary: TACE if response achieved

**SURVEILLANCE CRITERIA (LI-RADS-Based):**
- LR-1/LR-2 (benign): Routine at-risk surveillance
- LR-3 (intermediate): Short-interval imaging (3-6 months)
- LR-4 (probably HCC): Biopsy or short-interval imaging (3 months)
- **NOT for LR-5 (definite HCC)** → Requires active treatment

**POST-TREATMENT RESPONSE (LR-TR):**
- LR-TR Nonviable: Continue surveillance (no viable tumor)
- LR-TR Equivocal: Short-interval imaging (3 months) or biopsy
- LR-TR Viable: Requires retreatment - NOT surveillance

3. SAFETY REVIEW
- List any contraindications mentioned in guidelines
- Note any patient-specific concerns

4. GUIDELINE QUALITY ASSESSMENT
- Are the retrieved guidelines relevant to this case? (1-5 score)
- Are the guidelines recent enough? (1-5 score)
- Note any gaps in guideline coverage

REQUIRED JSON OUTPUT:
{
  "guideline_staging": {
    "applied_stage": "<BCLC stage>",
    "source": "<Recommendation ID and page>",
    "guideline_quote": "<exact quote supporting staging>",
    "staging_rationale": "<interpretation>"
  },
  "patient_specific_application": {
    "final_primary": "<treatment>",
    "final_secondary": "<treatment or null>",
    "final_tertiary": "<treatment or null>",
    "justification": "<reasoning with guideline citations>"
  },
  "safety_review": {
    "identified_contraindications": ["<list>"],
    "patient_considerations": "<notes>"
  },
  "guideline_quality_assessment": {
    "relevance_score": <1-5>,
    "recency_score": <1-5>,
    "quality_score": <1-5>,
    "coverage_gaps": "<any missing information>"
  }
}

Respond with ONLY the JSON:"""

    QUERY_PROMPT = """You are a medical librarian. Given this HCC patient case, generate a concise search query to retrieve relevant treatment guidelines.

CASE SUMMARY:
$vignette

Generate a 5-10 word search query focusing on:
- BCLC stage (if determinable)
- Key tumor characteristics
- Treatment modalities to consider

Output ONLY the search query, no explanation:"""

    def build(self, tier, vignette, context=""):
        if tier == TierConfig.TIER_1:
            return Template(self.TIER_1_PROMPT).substitute(vignette=vignette)
        elif tier == TierConfig.TIER_2:
            return Template(self.TIER_2_PROMPT).substitute(vignette=vignette)
        elif tier == TierConfig.TIER_3:
            return Template(self.TIER_3_PROMPT).substitute(
                vignette=vignette,
                context=context if context else "[No guideline context retrieved]"
            )
        else:
            raise ValueError(f"Unknown tier: {tier}")
    
    def build_query_prompt(self, vignette):
        return Template(self.QUERY_PROMPT).substitute(vignette=vignette)

# ============================================================================
# 6. Prompt validator
# ============================================================================

class PromptValidator:
    REQUIRED_TIER1 = ['primary_recommendation', 'bclc_stage']
    REQUIRED_TIER2 = ['final_recommendations', 'step2_staging']
    REQUIRED_TIER3 = ['patient_specific_application', 'guideline_staging']
    
    @classmethod
    def validate(cls, raw_text, tier):
        try:
            # Extract the JSON object from the reply
            candidate = TierConfig.extract_json_content(raw_text)
            if not candidate:
                logger.error("No JSON object found in LLM response")
                return False, "No JSON object found in response", None
            
            # Log the extracted JSON candidate for debugging
            logger.debug(f"Extracted JSON candidate (first 500 chars): {candidate[:500]}...")
            
            # JSON5 allows trailing commas
            try:
                data = json5.loads(candidate)
            except Exception as e:
                # Fall back to the standard parser
                try:
                    data = json.loads(candidate)
                except Exception as e2:
                    logger.error(f"JSON parsing failed. JSON5 error: {str(e)}, JSON error: {str(e2)}")
                    logger.error(f"Failed JSON (last 200 chars): ...{candidate[-200:]}")
                    return False, f"JSON Syntax Error: {str(e)}", None

            # Check that the required keys are present
            req = []
            if tier == TierConfig.TIER_1: req = cls.REQUIRED_TIER1
            elif tier == TierConfig.TIER_2: req = cls.REQUIRED_TIER2
            elif tier == TierConfig.TIER_3: req = cls.REQUIRED_TIER3
            
            # Tier 2: accept recommendations nested one level down
            if tier == TierConfig.TIER_2 and "final_recommendations" not in data:
                for k, v in data.items():
                    if isinstance(v, dict) and "primary" in v:
                        data["final_recommendations"] = v
                        break
            
            missing = [k for k in req if k not in data]
            if missing: 
                logger.warning(f"Missing required keys for {tier}: {missing}. Available keys: {list(data.keys())}")
                return False, f"Missing keys: {missing}", data
            
            return True, "Valid", data
            
        except Exception as e:
            logger.error(f"Validator crashed: {str(e)}")
            return False, f"Validator Crash: {str(e)}", None

# ============================================================================
# 7. Guideline retrieval
# ============================================================================

class HCCGuidelineRAG:
    def __init__(self, db_path="./chroma_db_store"):
        self.db_path = db_path
        self.client = None
        self.embedder = None
        self.collection_name = "hcc_guidelines_final"

    def _init_db(self):
        if self.client is None:
            try:
                __import__('pysqlite3')
                import sys
                sys.modules['sqlite3'] = sys.modules.pop('pysqlite3')
            except ImportError: 
                pass

            import chromadb
            from sentence_transformers import SentenceTransformer
            
            self.client = chromadb.PersistentClient(path=self.db_path)
            self.embedder = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')

    def _clean_dict(self, d):
        if not d: return "None"
        return ", ".join([f"{k}: {v}" for k, v in d.items()])

    def build_db(self, json_data):
        self._init_db()
        try: 
            self.client.delete_collection(self.collection_name)
        except: 
            pass
        col = self.client.create_collection(self.collection_name)
        
        docs, metas, ids = [], [], []
        i = 0
        
        for mod_name, mod_data in json_data.get('treatment_modalities', {}).items():
            for scen in mod_data.get('clinical_scenarios', []):
                rec_id = scen.get('recommendation_id', 'N/A')
                page_num = scen.get('page_number', 'N/A')
                
                eligibility = self._clean_dict(scen.get('tumor_eligibility', {})) + " | " + self._clean_dict(scen.get('patient_eligibility', {}))
                contras = ", ".join([c.get('criterion', '') for c in scen.get('absolute_contraindications', [])])
                
                text = f"SOURCE ID: {rec_id} (Page: {page_num})\n"
                text += f"Treatment: {mod_data.get('metadata', {}).get('display_name', mod_name)}\n"
                text += f"Scenario: {scen.get('clinical_scenario', 'General')}\n"
                text += f"Criteria: {eligibility}\n"
                text += f"Contraindications: {contras}\n"
                text += f"Recommendation: {scen.get('when_to_use_' + mod_name.split('_')[-1], '')}\n"
                
                if scen.get('primary_citation'):
                    text += f"Guideline Text: \"{scen['primary_citation'].get('full_quote', '')}\""
                
                docs.append(text)
                metas.append({"modality": mod_name, "id": str(rec_id)})
                ids.append(f"doc_{i}")
                i += 1
        
        if docs: 
            col.add(documents=docs, metadatas=metas, ids=ids)
        return len(docs)

    def retrieve(self, query, top_k=4):
        self._init_db()
        col = self.client.get_collection(self.collection_name)
        emb = self.embedder.encode(query).tolist()
        res = col.query(query_embeddings=[emb], n_results=top_k)
        
        context = []
        if res['documents']:
            for i, doc in enumerate(res['documents'][0]):
                context.append(f"--- EXCERPT {i+1} ---\n{doc}")
        return "\n\n".join(context)

# ============================================================================
# 8. Model calls
# ============================================================================

@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=10),
    retry=lambda retry_state: (
        'EOF' in str(retry_state.outcome.exception()) or 
        'Connection' in str(retry_state.outcome.exception()) or
        ('HTTP 500' in str(retry_state.outcome.exception()))
    ) if retry_state.outcome and retry_state.outcome.failed else False,
    before_sleep=lambda retry_state: logger.warning(
        f"Retry attempt {retry_state.attempt_number} after error: {retry_state.outcome.exception()}"
    )
)
def call_model(base_url, api_key, model_key, prompt):
    """Send one prompt to the model server and return the text of the reply."""
    tag = MODELS.get(model_key, {}).get("ollama_tag", model_key)
    headers = {"Content-Type": "application/json"}
    if api_key and api_key.strip():
        headers["Authorization"] = f"Bearer {api_key}"
    payload = {
        "model": tag,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "options": INFERENCE,
    }
    base = base_url.rstrip("/")
    try:
        # Open WebUI proxies Ollama under /ollama; a plain Ollama server does not
        r = requests.post(f"{base}/ollama/api/chat", headers=headers, json=payload, timeout=900)
        if r.status_code == 404:
            r = requests.post(f"{base}/api/chat", headers=headers, json=payload, timeout=900)
        if r.status_code != 200:
            raise Exception(f"HTTP {r.status_code}: {r.text}")
        return r.json()["message"]["content"]
    except Exception as e:
        raise Exception(f"API Error: {e}")

# ============================================================================
# 9. Results
# ============================================================================

class OutputStandardizer:
    ALLOWED_CATEGORIES = {
        'Resection': ['resection', 'surgery', 'hepatectomy', 'surgical'],
        'Transplantation': ['transplant', 'olt', 'living donor'],
        'Ablation': ['ablation', 'rfa', 'mwa', 'radiofrequency', 'microwave', 'percutaneous'],
        'TACE': ['tace', 'chemoembolization', 'transarterial chemoembolization'],
        'TARE': ['tare', 'radioembolization', 'y90', 'sirt'],
        'SBRT': ['sbrt', 'radiation', 'radiotherapy', 'stereotactic'],
        'Systemic therapy': ['systemic', 'sorafenib', 'lenvatinib', 'atezolizumab', 'bevacizumab', 'immunotherapy', 'tki'],
        'Best supportive care': ['supportive', 'palliative', 'hospice', 'bsc'],
        'Continue surveillance': ['surveillance', 'observation', 'monitor']
    }

    @staticmethod
    def standardize(text):
        if not text or not isinstance(text, str):
            return "None"
        
        text_lower = text.lower().strip()
        
        # 1. Exact match check first
        for category in OutputStandardizer.ALLOWED_CATEGORIES:
            if text_lower == category.lower():
                return category
                
        # 2. Priority keyword matching for common conditional phrases
        # Handle cases like "Systemic therapy if TACE not feasible"
        # The MAIN recommendation is usually at the START of the text
        
        # Check first 30 characters for primary intent (before "if", "or", "unless", etc.)
        text_prefix = text_lower.split('if')[0].split('or')[0].split('unless')[0].split(',')[0].strip()[:50]
        
        # Try to match on the prefix first (this is likely the primary recommendation)
        for category, keywords in OutputStandardizer.ALLOWED_CATEGORIES.items():
            for kw in keywords:
                if kw in text_prefix:
                    return category
        
        # 3. Fallback: Full text keyword search
        # We check specific terms before generic ones
        for category, keywords in OutputStandardizer.ALLOWED_CATEGORIES.items():
            for kw in keywords:
                if kw in text_lower:
                    return category
                    
        # 4. No match: keep the original text
        return text

class ResultsCollector:
    """Collects one row per patient, model and tier and saves them as CSV."""

    def __init__(self, output_dir=OUTPUT_DIR):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.all_results = []
        self.current_metrics = {}
        self._start_time = None
    
    def start_case(self, study_id, model, tier, patient_data):
        """Initialize a new case record with complete ground truth."""
        self.current_metrics = {
            # IDENTIFIERS
            "study_id": study_id,
            "model": model,
            "tier": tier,
            "timestamp": datetime.now().isoformat(),
            
            # MDT GROUND TRUTH
            "mdt_primary_recommendation": self._normalize_empty(patient_data.get('mdt_primary_recommendation')),
            "mdt_secondary_recommendation": self._normalize_empty(patient_data.get('mdt_secondary_recommendation')),
            "mdt_tertiary_recommendation": self._normalize_empty(patient_data.get('mdt_tertiary_recommendation')),
            
            # MDT CLINICAL CONTEXT
            "mdt_bclc_stage": self._normalize_empty(patient_data.get('BCLC stage')),
            "mdt_child_pugh_class": self._normalize_empty(patient_data.get('child_pugh_class')),
            "mdt_date": self._normalize_empty(patient_data.get('Date of MDT decision')),
            
            # PATIENT CHARACTERISTICS
            "patient_age": self._normalize_empty(patient_data.get('age')),
            "patient_sex": self._normalize_empty(patient_data.get('sex')),
            "patient_ecog": self._normalize_empty(patient_data.get('ecog')),
            "patient_etiology": self._normalize_empty(patient_data.get('etiology')),
            "patient_child_pugh_score": self._normalize_empty(patient_data.get('child_pugh_score')),
            "patient_meld": self._normalize_empty(patient_data.get('meld')),
            "patient_tumor_number": self._normalize_empty(patient_data.get('tumor_number')),
            "patient_largest_tumor_cm": self._normalize_empty(patient_data.get('largest_tumor_size_cm')),
            "patient_vascular_invasion": self._normalize_empty(patient_data.get('vascular_invasion')),
            "patient_extrahepatic_spread": self._normalize_empty(patient_data.get('extrahepatic_spread')),
            
            # LLM OUTPUT PLACEHOLDERS
            "llm_primary_recommendation": None,
            "llm_secondary_recommendation": None,
            "llm_tertiary_recommendation": None,
            "llm_bclc_stage": None,
            "llm_clinical_reasoning": None,
            "llm_contraindications": None,
            
            # RAG-SPECIFIC
            "rag_search_query": None,
            "rag_source_citations": None,
            "rag_guideline_quality": None,
            "rag_citation_recency": None,
            
            # TECHNICAL METRICS
            "inference_time_ms": 0,
            "json_valid": False,
            "json_parse_error": None,
            "response_length_chars": 0
        }
        
        self._start_time = time.time()
    
    def _normalize_empty(self, val):
        """Convert NaN/None/empty to None for consistency."""
        if pd.isna(val) or val == "" or str(val).strip().lower() in ['nan', 'none', 'not documented']:
            return None
        return str(val).strip()
    
    def set_rag_context(self, search_query, retrieved_chunks=None):
        """Store RAG retrieval metadata (Tier 3 only)."""
        self.current_metrics["rag_search_query"] = search_query
        if retrieved_chunks:
            sources = []
            for chunk in retrieved_chunks:
                source_match = re.search(r'SOURCE ID: ([^\(]+)', chunk)
                if source_match:
                    sources.append(source_match.group(1).strip())
            self.current_metrics["rag_source_citations"] = "; ".join(sources) if sources else None
    
    def end_inference(self, raw_response, parsed_response, valid_json):
        """Record LLM performance and calculate all scores."""
        duration = (time.time() - self._start_time) * 1000
        self.current_metrics["inference_time_ms"] = round(duration, 2)
        self.current_metrics["json_valid"] = valid_json
        self.current_metrics["response_length_chars"] = len(raw_response) if raw_response else 0
        
        # Defaults
        raw_p, raw_s, raw_t = "Error", "None", "None"

        if valid_json and parsed_response:
            # Tier 3 Schema
            if "patient_specific_application" in parsed_response:
                rec_data = parsed_response.get("patient_specific_application", {})
                raw_p = rec_data.get("final_primary")
                raw_s = rec_data.get("final_secondary")
                raw_t = rec_data.get("final_tertiary")
                
                staging_data = parsed_response.get("guideline_staging", {})
                self.current_metrics["llm_bclc_stage"] = staging_data.get("applied_stage")
                self.current_metrics["llm_clinical_reasoning"] = rec_data.get("justification")
                
                contra_data = parsed_response.get("safety_review", {})
                if isinstance(contra_data, dict):
                    contras = contra_data.get("identified_contraindications", [])
                    if isinstance(contras, list):
                        self.current_metrics["llm_contraindications"] = "; ".join(contras) if contras else None
                
                quality_data = parsed_response.get("guideline_quality_assessment", {})
                if isinstance(quality_data, dict):
                    self.current_metrics["rag_guideline_quality"] = quality_data.get("quality_score")
                    self.current_metrics["rag_citation_recency"] = quality_data.get("recency_score")
            
            # Tier 2 Schema
            elif "final_recommendations" in parsed_response:
                rec_data = parsed_response.get("final_recommendations", {})
                raw_p = rec_data.get("primary")
                raw_s = rec_data.get("secondary")
                raw_t = rec_data.get("tertiary")
                
                
                staging_data = parsed_response.get("step2_staging", {})
                if isinstance(staging_data, dict):
                    self.current_metrics["llm_bclc_stage"] = staging_data.get("assigned_stage")
                
                self.current_metrics["llm_clinical_reasoning"] = rec_data.get("rationale")
                
                safety_data = parsed_response.get("step3_safety", {})
                if isinstance(safety_data, dict):
                    contras = safety_data.get("contraindications", [])
                    if isinstance(contras, list):
                        self.current_metrics["llm_contraindications"] = "; ".join(contras) if contras else None
            
            # Tier 1 Schema
            else:
                raw_p = parsed_response.get("primary_recommendation")
                raw_s = parsed_response.get("secondary_recommendation")
                raw_t = parsed_response.get("tertiary_recommendation")
                self.current_metrics["llm_bclc_stage"] = parsed_response.get("bclc_stage")
                self.current_metrics["llm_clinical_reasoning"] = parsed_response.get("clinical_reasoning")
        
        else:
            self.current_metrics["json_parse_error"] = "JSON parsing failed" if not valid_json else None

        # Map each answer to a standard treatment name
        self.current_metrics["llm_primary_recommendation"] = OutputStandardizer.standardize(raw_p)
        self.current_metrics["llm_secondary_recommendation"] = OutputStandardizer.standardize(raw_s)
        self.current_metrics["llm_tertiary_recommendation"] = OutputStandardizer.standardize(raw_t)
        
        self.all_results.append(self.current_metrics.copy())
    
    def save_batch(self):
        """Export complete metrics to CSV."""
        if not self.all_results:
            logger.warning("No results to save")
            return None
        
        df = pd.DataFrame(self.all_results)
        
        priority_cols = [
            "study_id", "model", "tier", "timestamp",
            "mdt_primary_recommendation", "mdt_secondary_recommendation", "mdt_tertiary_recommendation",
            "llm_primary_recommendation", "llm_secondary_recommendation", "llm_tertiary_recommendation",
        ]
        
        other_cols = [c for c in df.columns if c not in priority_cols]
        final_order = [c for c in priority_cols if c in df.columns] + other_cols
        df = df[final_order]
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = self.output_dir / f"results_{timestamp}.csv"
        df.to_csv(filename, index=False)
        
        logger.info(f"Saved {len(df)} records to {filename}")
        return str(filename)

# ============================================================================
# 10. Application
# ============================================================================

def load_patients(csv_file):
    """Read the REDCap export and merge the rows of each patient into one."""
    raw = InputValidator.filter_post_llm_columns(pd.read_csv(csv_file))
    df = InputValidator.normalize_columns(raw)
    if "study_id" in df.columns:
        df = df.groupby("study_id", as_index=False).apply(
            lambda g: g.ffill().bfill().infer_objects(copy=False).iloc[-1], include_groups=False
        ).reset_index(drop=True)
    return InputValidator.filter_invalid_mdt_decisions(df)


def retrieve_context(vignette, url, key, search_model):
    """Tier 3: the first selected model writes the query, then the guideline is searched."""
    query = call_model(url, key, search_model, st.session_state.builder.build_query_prompt(vignette))
    query = query.strip().replace('"', '').replace("Search Query:", "")
    return query, st.session_state.rag.retrieve(query)


def run_tier(tier, vignette, row, context, url, key, model):
    """Return the raw reply, the parsed reply and whether it was valid."""
    if tier == TierConfig.TIER_4:
        agent = MultiStepRAG(url, key, model, st.session_state.rag)
        parsed = agent.run(vignette, row)
        return json.dumps(parsed, indent=2), parsed, True
    prompt = st.session_state.builder.build(tier, vignette, context if tier == TierConfig.TIER_3 else "")
    raw = call_model(url, key, model, prompt)
    valid, _, parsed = PromptValidator.validate(raw, tier)
    return raw, parsed, valid


def main():
    if "rag" not in st.session_state:
        st.session_state.rag = HCCGuidelineRAG()
        st.session_state.gen = VignetteGenerator()
        st.session_state.builder = HCCPromptBuilder()

    st.title("HCC-L3M")

    with st.sidebar:
        st.header("Settings")
        url = st.text_input("Server URL", SERVER_URL)
        key = st.text_input("API key", API_KEY, type="password")
        models = st.multiselect("Models", list(MODELS), default=list(MODELS),
                                format_func=lambda m: MODELS[m]["display_name"])
        tiers = st.multiselect("Prompting tiers", TierConfig.ALL_TIERS, default=[TierConfig.TIER_1])
        st.caption(f"Temperature {INFERENCE['temperature']}, seed {INFERENCE['seed']}")

    st.subheader("1. Guideline (Tiers 3 and 4)")
    kb_file = st.file_uploader("Guideline JSON", type=["json"])
    if kb_file and st.session_state.get("kb_name") != kb_file.name:
        n_chunks = st.session_state.rag.build_db(json.load(kb_file))
        st.session_state.kb_name = kb_file.name
        st.success(f"{n_chunks} guideline excerpts indexed")

    st.subheader("2. Patients")
    csv_file = st.file_uploader("REDCap export (CSV, labels)", type=["csv"])
    if not csv_file:
        return
    df = load_patients(csv_file)
    valid, message = InputValidator.validate_csv(df)
    if not valid:
        st.error(message)
        return
    st.dataframe(df, height=250)
    limit = st.number_input("Number of patients to run", 1, len(df), len(df))

    st.subheader("3. Run")
    needs_guideline = {TierConfig.TIER_3, TierConfig.TIER_4} & set(tiers)
    if needs_guideline and "kb_name" not in st.session_state:
        st.warning("Tiers 3 and 4 need a guideline file.")
        return
    if st.button("Start", type="primary", disabled=not (models and tiers)):
        collector = ResultsCollector()
        progress, table = st.progress(0.0), st.empty()
        total, done = int(limit) * len(models) * len(tiers), 0

        for _, row in df.head(int(limit)).iterrows():
            vignette = st.session_state.gen.generate(row)
            query, context = None, ""
            if TierConfig.TIER_3 in tiers:
                try:
                    query, context = retrieve_context(vignette, url, key, models[0])
                except Exception as e:
                    logger.error(f"Retrieval error: {e}")

            for model in models:
                for tier in tiers:
                    collector.start_case(row.get("study_id"), model, tier, row)
                    if tier == TierConfig.TIER_3 and context:
                        collector.set_rag_context(query, context.split("\n\n--- EXCERPT"))
                    try:
                        raw, parsed, ok = run_tier(tier, vignette, row, context, url, key, model)
                        collector.end_inference(raw, parsed, ok)
                    except Exception as e:
                        st.error(f"{row.get('study_id')}, {model}, {tier}: {e}")
                    done += 1
                    progress.progress(done / total)
                    table.dataframe(pd.DataFrame(collector.all_results))

        st.session_state.result_file = collector.save_batch()

    if st.session_state.get("result_file"):
        st.success(f"Results saved to {st.session_state.result_file}")
        with open(st.session_state.result_file, "rb") as f:
            st.download_button("Download results (CSV)", f, "results.csv", "text/csv")


if __name__ == "__main__":
    main()
