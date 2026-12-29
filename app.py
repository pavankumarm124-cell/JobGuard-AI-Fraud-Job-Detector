import streamlit as st
from pathlib import Path
from detector import analyze, load_model

st.set_page_config(page_title='JobGuard | Job Ad Screening', page_icon='🔎', layout='wide')
st.title('🔎 JobGuard')
st.caption('AI-assisted fraudulent job advertisement screening')
st.info('Screening aid, not a verdict. A low score does not prove a job is genuine.')
root = Path(__file__).resolve().parent
@st.cache_resource
def get_model():
    return load_model(root/'model.joblib')
model = get_model()
if model is None:
    st.caption('Rule screening active. Run python train.py to enable the demo ML model.')
else:
    st.caption('Demo ML model enabled (trained on synthetic examples).')
examples = {'Choose an example':'', 'Suspicious example':'Urgent hiring! No interview. Pay a registration fee and contact via WhatsApp only. Guaranteed income.', 'Ordinary example':'We are hiring a junior data analyst. Responsibilities include SQL reporting and dashboard development. Apply through our careers page. Interview and skills assessment required.'}
choice = st.selectbox('Load sample text', list(examples))
if 'last_choice' not in st.session_state: st.session_state.last_choice = choice
if 'ad_text' not in st.session_state: st.session_state.ad_text = ''
if choice != st.session_state.last_choice:
    st.session_state.ad_text = examples[choice]
    st.session_state.last_choice = choice
ad = st.text_area('Paste the job advertisement', key='ad_text', height=220, max_chars=30000)
if st.button('Analyze advertisement', type='primary'):
    if not ad.strip(): st.warning('Paste a job advertisement first.')
    else:
        result = analyze(ad, model)
        a,b = st.columns(2)
        a.metric('Rule risk score', f"{result['score']}/100")
        b.metric('Risk band', result['risk'])
        st.progress(result['score']/100)
        st.caption('Rule bands: 0–19 low, 20–49 medium, 50–100 high. Scores are not fraud probabilities.')
        if result['ml_score'] is not None:
            st.metric('Demo model score', f"{result['ml_score']:.1%}")
            st.caption('Model estimate on synthetic training data; not calibrated or validated for real job ads.')
        st.subheader('Detected indicators')
        if result['flags']:
            for f in result['flags']:
                st.write(f"**{f['reason']}** (+{f['points']}) — {f['evidence']}")
        else: st.write('No configured indicators matched. This does not establish authenticity.')
        st.subheader('Recommended checks')
        st.write('Verify the employer on its official careers site, independently confirm the recruiter, and never share OTPs or pay to secure a job.')
