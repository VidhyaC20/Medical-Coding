import os
import json
import streamlit as st
from openai import OpenAI
from dotenv import load_dotenv

st.set_page_config(
    page_title="Multi-Agent Medical Coding AI",
    layout="wide"
)

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #07111f 0%, #102a43 45%, #061621 100%);
    color: #ffffff;
}

.main-title {
    font-size: 42px;
    font-weight: 800;
    text-align: center;
    color: #ffffff;
    margin-bottom: 5px;
}

.agent-box {
    background: rgba(0, 191, 255, 0.12);
    border-left: 5px solid #00c8ff;
    padding: 18px;
    border-radius: 14px;
    margin: 15px 0;
}

.success-box {
    background: rgba(0, 255, 128, 0.12);
    border-left: 5px solid #00ff88;
    padding: 18px;
    border-radius: 14px;
}

.warning-box {
    background: rgba(255, 193, 7, 0.15);
    border-left: 5px solid #ffc107;
    padding: 18px;
    border-radius: 14px;
}

.reject-box {
    background: rgba(255, 77, 77, 0.15);
    border-left: 5px solid #ff4d4d;
    padding: 18px;
    border-radius: 14px;
}

.stButton > button {
    width: 100%;
    background: linear-gradient(90deg, #00c8ff, #0077ff);
    color: white;
    border: none;
    border-radius: 14px;
    padding: 14px 24px;
    font-size: 18px;
    font-weight: 700;
}

textarea {
    border-radius: 16px !important;
}

[data-testid="stMetric"] {
    background: rgba(255,255,255,0.08);
    padding: 18px;
    border-radius: 18px;
    border: 1px solid rgba(255,255,255,0.15);
}

[data-testid="stMetric"] label {
    color: white !important;
}

[data-testid="stMetricValue"] {
    color: white !important;
}

[data-testid="stMetricLabel"] {
    color: white !important;
}

hr {
    border: 1px solid rgba(255,255,255,0.12);
}
</style>
""", unsafe_allow_html=True)

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


# LLM
# LLM
def call_llm(prompt):

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system",
                "content": "You are a professional AI assistant. Return only valid JSON."
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.1
    )

    content = response.choices[0].message.content.strip()
    content = content.replace("```json", "").replace("```", "").strip()

    return json.loads(content)


# Agent 1: Medical Extraction
def medical_extraction_agent(summary):
    prompt = f"""
You are a Medical Extraction Agent.

Your task:
Extract important medical details from the doctor's summary.

Doctor Summary:
{summary}

Return only JSON in this format:

{{
  "patient_name": "string",
  "diagnosed": "Yes / No",
  "diseases": ["disease 1", "disease 2"],
  "procedures": ["procedure 1", "procedure 2"],
  "treatments": ["treatment 1", "treatment 2"],
  "estimated_cost": number
}}

Rules:
- If patient name is not available, use "Demo Patient".
- If cost is not available, use 5000.
- Do not add extra explanation.
"""
    return call_llm(prompt)


# Agent 2: Medical Coding

def medical_coding_agent(extracted_data):
    prompt = f"""
You are a Medical Coding Agent.

Your task:
Assign suitable medical codes for diseases, procedures, treatments, medicines, and equipment.

Use:
- ICD-10 codes for diseases and diagnosis
- CPT codes for procedures and treatments
- HCPCS for drugs and equipment
- ICD-10-PCS for inpatient hospital procedures

Extracted Medical Data:
{json.dumps(extracted_data, indent=2)}

Return only JSON in this format:

{{
  "coded_items": [
    {{
      "medical_term": "string",
      "suggested_code": "string",
      "code_type": "ICD-10 / CPT / HCPCS / ICD-10-PCS",
      "reason": "short reason",
      "confidence": 0.0
    }}
  ]
}}

Rules:
- Use realistic medical codes.
- Do not invent unrelated codes.
- Keep reason simple.
"""
    return call_llm(prompt)


# Agent 3: Insurance Claim Decision

def insurance_claim_agent(extracted_data, coded_data):
    prompt = f"""
You are an advanced AI Insurance Claim Decision Agent.

Your responsibility:
1. Analyze the disease, diagnosis, procedure, treatment, and medical codes.
2. Estimate realistic hospital treatment cost based on medical severity.
3. Decide insurance approval status.
4. Estimate approved insurance amount intelligently.

Insurance Rules:
- Minor diseases usually cost low.
- Moderate diseases require medium claim amount.
- Major surgeries and critical diseases require high claim amount.
- Cosmetic or beauty-related treatments are usually rejected.
- Insurance generally approves 70% to 90% of medically necessary treatments.
- Very expensive treatments may be partially approved due to policy limits.
- Non-medically necessary treatments should be rejected.
- Critical illnesses may have capped approvals.
- Use realistic healthcare reasoning similar to real insurance companies.

Medical Extraction Data:
{json.dumps(extracted_data, indent=2)}

Medical Coding Data:
{json.dumps(coded_data, indent=2)}

Return ONLY valid JSON.

JSON Format:
{{
  "claim_status": "Approved / Partially Approved / Rejected",
  "disease_severity": "Low / Moderate / High / Critical",
  "estimated_amount": number,
  "estimated_approved_amount": number,
  "coverage_percentage": number,
  "reason": "string",
  "approved_items": ["item1"],
  "rejected_items": ["item1"]
}}

Rules:
- Use intelligent medical reasoning.
- Use realistic insurance logic.
- Do not generate random amounts.
- Approved amount must be less than or equal to estimated amount.
- Cosmetic procedures should usually be rejected.
- Critical illness can be partially approved based on policy limits.
"""
    return call_llm(prompt)


# Agent 4: Approved Amount Distribution

def amount_distribution_agent(extracted_data, coded_data, claim_data):
    prompt = f"""
You are an AI Insurance Amount Distribution Agent.

Your responsibility:
Distribute the total approved insurance amount intelligently across all medical coding items.

Medical Extraction Data:
{json.dumps(extracted_data, indent=2)}

Medical Coding Data:
{json.dumps(coded_data, indent=2)}

Insurance Claim Data:
{json.dumps(claim_data, indent=2)}

Instructions:
- Analyze disease severity, procedure importance, medicines, diagnosis, and treatments.
- Split the total approved amount across all coding items intelligently.
- CPT procedure/service codes usually receive higher allocation.
- ICD-10 diagnosis codes usually receive moderate allocation.
- HCPCS medicines/equipment codes usually receive smaller allocation.
- ICD-10-PCS inpatient procedure codes can receive high allocation.
- Important procedures should receive more amount than supportive treatments.
- Do NOT distribute equal amounts blindly.
- Use realistic insurance billing reasoning.
- The total distributed amount should equal the approved insurance amount.
- Do not generate random allocation.

Return ONLY valid JSON.

JSON Format:
{{
  "distributed_amounts": [
    {{  
      "medical_term": "string",
      "suggested_code": "string",
      "code_type": "string",
      "split_approved_amount": number,
      "distribution_reason": "string"
    }}
  ]
}}

Rules:
- Every coded item must be included in distributed_amounts.
- split_approved_amount must be a number.
- Keep the distribution reason short and professional.
"""
    return call_llm(prompt)


# UI

st.markdown(
    "<div class='main-title'>Multi-Agent AI Medical Coding System</div>",
    unsafe_allow_html=True
)

doctor_summary = st.text_area(
    "Enter Doctor Summary",
    placeholder="Type the doctor's summary here...",
    height=180
)

if st.button("Run Multi-Agent AI System"):

    if not doctor_summary.strip():
        st.warning("Please enter the doctor summary before running the AI system.")

    else:
        try:
            with st.spinner("Agent 1 is extracting medical details..."):
                extracted_data = medical_extraction_agent(doctor_summary)

            with st.spinner("Agent 2 is assigning medical codes..."):
                coded_data = medical_coding_agent(extracted_data)

            with st.spinner("Agent 3 is processing insurance claim..."):
                claim_data = insurance_claim_agent(extracted_data, coded_data)

            with st.spinner("Agent 4 is distributing approved amount across medical codes..."):
                distributed_data = amount_distribution_agent(
                    extracted_data,
                    coded_data,
                    claim_data
                )

            st.markdown("---")

            col1, col2, col3 = st.columns(3)
            col1.metric("Patient Name", extracted_data["patient_name"])
            col2.metric("Estimated Cost", f"₹{extracted_data['estimated_cost']}")
            col3.metric("Approved Amount", f"₹{claim_data['estimated_approved_amount']}")

            st.markdown(
                "<div class='agent-box'><h3>Agent 1: Medical Extraction Output</h3></div>",
                unsafe_allow_html=True
            )
            st.json(extracted_data)

            st.markdown(
                "<div class='agent-box'><h3>Agent 2: Medical Coding Output</h3></div>",
                unsafe_allow_html=True
            )
            st.dataframe(coded_data["coded_items"], use_container_width=True)

            status = claim_data["claim_status"]

            if status == "Approved":
                st.markdown(
                    f"<div class='success-box'><h3>✅ Claim Status: {status}</h3><p>{claim_data['reason']}</p></div>",
                    unsafe_allow_html=True
                )
            elif status == "Partially Approved":
                st.markdown(
                    f"<div class='warning-box'><h3>⚠️ Claim Status: {status}</h3><p>{claim_data['reason']}</p></div>",
                    unsafe_allow_html=True
                )
            else:
                st.markdown(
                    f"<div class='reject-box'><h3>❌ Claim Status: {status}</h3><p>{claim_data['reason']}</p></div>",
                    unsafe_allow_html=True
                )

            st.markdown(
                "<div class='agent-box'><h3>Agent 4: Approved Amount Distribution Output</h3></div>",
                unsafe_allow_html=True
            )
            st.dataframe(distributed_data["distributed_amounts"], use_container_width=True)

            st.subheader("Final Structured Output")

            final_rows = []

            for item in distributed_data["distributed_amounts"]:
                final_rows.append({
                    "S.No": len(final_rows) + 1,
                    "Patient Name": extracted_data["patient_name"],
                    "Diagnosed": extracted_data["diagnosed"],
                    "Disease / Procedure Name": item["medical_term"],
                    "Suggested Code": item["suggested_code"],
                    "Code Type": item["code_type"],
                    "Claim Status": claim_data["claim_status"],
                    "Reason": item["distribution_reason"],
                    "Split Approved Amount": item["split_approved_amount"]
                })

            st.dataframe(final_rows, use_container_width=True)

        except Exception as e:
            st.error("AI response error. Please try again.")
            st.code(str(e))