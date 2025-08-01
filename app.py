import streamlit as st
import mysql.connector
import PyPDF2
from io import BytesIO
import docx2txt
from sentence_transformers import SentenceTransformer, util
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from keybert import KeyBERT
import bcrypt

import nltk
nltk.download('stopwords')


PROGRAMMING_LANGUAGES = ["python", "java", "c++", "sql", "php", "javascript", "c#", "typescript"]
TOOLS = ["docker", "git", "jira", "linux", "postman", "figma", "vscode"]
SOFT_SKILLS = ["communication", "leadership", "teamwork", "problem-solving", "creativity"]
DEGREES = ["bachelor", "master", "phd", "engineering", "baccalaureate"]
ALL_SKILLS = PROGRAMMING_LANGUAGES + TOOLS + SOFT_SKILLS + DEGREES

if "logged_in" not in st.session_state:
    st.session_state.logged_in = False
if "username" not in st.session_state:
    st.session_state.username = ""
if "role" not in st.session_state:
    st.session_state.role = ""

conn = mysql.connector.connect(
    host='localhost', user='root', password='', database='stage2025'
)
cursor = conn.cursor()

@st.cache_resource
def load_model():
    return SentenceTransformer('all-mpnet-base-v2')

model = load_model()

@st.cache_resource
def load_kw_model():
    return KeyBERT(model)

kw_model = load_kw_model()

def add_user(username, raw_password, role="candidate"):
    hashed_pw = bcrypt.hashpw(raw_password.encode(), bcrypt.gensalt()).decode('utf-8')
    cursor.execute("INSERT INTO users (username, password, role) VALUES (%s, %s, %s)", (username, hashed_pw, role))
    conn.commit()

def add_job(title, description, location, contract_type, work_mode, experience_level, custom_keywords=""):
    cursor.execute("""
        INSERT INTO jobs (title, description, posted_date, location, contract_type, work_mode, experience_level, custom_keywords)
        VALUES (%s, %s, NOW(), %s, %s, %s, %s, %s)
    """, (title, description, location, contract_type, work_mode, experience_level, custom_keywords))
    conn.commit()

def get_jobs():
    cursor.execute("SELECT id, title, description, posted_date, location, contract_type, work_mode, experience_level, custom_keywords FROM jobs")
    return cursor.fetchall()

def delete_job(job_id):
    cursor.execute("UPDATE candidates SET matched_job_id = NULL WHERE matched_job_id = %s", (job_id,))
    cursor.execute("DELETE FROM jobs WHERE id = %s", (job_id,))
    conn.commit()

def extract_skills(text, skill_list=ALL_SKILLS):
    text = text.lower()
    return [skill for skill in skill_list if skill in text]

def keybert_keywords(text, top_n=10):
    return set([kw[0] for kw in kw_model.extract_keywords(text, top_n=top_n)])

def encode_job(description, custom_keywords, desc_weight=0.7, kw_weight=0.3):
    desc_embed = model.encode(description, convert_to_tensor=True, normalize_embeddings=True)
    if custom_keywords:
        kw_embed = model.encode(custom_keywords, convert_to_tensor=True, normalize_embeddings=True)
        combined = desc_embed * desc_weight + kw_embed * kw_weight
        combined = combined / combined.norm()
    else:
        combined = desc_embed
    return combined

def semantic_phrase_score(phrases, cv_text, model, threshold=0.6):
    if not phrases:
        return 0.0
    phrase_embeddings = model.encode(phrases, convert_to_tensor=True)
    cv_embedding = model.encode(cv_text, convert_to_tensor=True)
    scores = util.cos_sim(phrase_embeddings, cv_embedding)
    matched_count = sum(sim.item() >= threshold for sim in scores)
    return (matched_count / len(phrases)) * 100


def preprocess_text(text):
    import re
    from nltk.corpus import stopwords
    stop_words = set(stopwords.words('english'))
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text.lower())
    words = text.split()
    return ' '.join([w for w in words if w not in stop_words])

def find_all_matches(cv_text, jobs, top_n=3):
    results = []
    cv_text_clean = preprocess_text(cv_text)
    cv_embed = model.encode(cv_text, convert_to_tensor=True, normalize_embeddings=True)
    cv_skills = set(extract_skills(cv_text))

    for job in jobs:
        job_id, title, description, posted_date, location, contract_type, work_mode, experience_level, custom_keywords = job
        full_jd = description + " " + (custom_keywords or "")
        jd_embed = encode_job(description, custom_keywords)
        jd_text_clean = preprocess_text(full_jd)

        bert_score = util.pytorch_cos_sim(cv_embed, jd_embed).item() * 100
        vectorizer = TfidfVectorizer()
        vectors = vectorizer.fit_transform([cv_text_clean, jd_text_clean])
        tfidf_score = cosine_similarity(vectors[0], vectors[1])[0][0] * 100

        jd_skills = set(extract_skills(full_jd))
        matched_skills = jd_skills & cv_skills
        skill_score = (len(matched_skills) / len(jd_skills) * 100) if jd_skills else 0

        custom_phrases = [kw.strip() for kw in (custom_keywords or "").split(",") if kw.strip()]
        phrase_score = semantic_phrase_score(custom_phrases, cv_text, model)

        combined_score = round(
            0.2 * bert_score +
            0.3 * skill_score +
            0.4 * phrase_score +
            0.1 * tfidf_score, 2
        )
        results.append({
            "job_id": job_id,
            "title": title,
            "score": combined_score,
            "bert": bert_score,
            "tfidf": tfidf_score,
            "skills": skill_score,
            "phrases": phrase_score
        })

    return sorted(results, key=lambda x: x["score"], reverse=True)[:top_n]


# 🚪 LOGIN / REGISTER
if not st.session_state.logged_in:
    st.title("🔐 Login or Register")
    login_user = st.text_input("Username")
    login_pass = st.text_input("Password", type="password")

    if st.button("Login"):
        cursor.execute("SELECT password, role FROM users WHERE username=%s", (login_user,))
        result = cursor.fetchone()
        if result:
            stored_pw, role = result
            if bcrypt.checkpw(login_pass.encode(), stored_pw.encode()):
                st.session_state.logged_in = True
                st.session_state.username = login_user
                st.session_state.role = role
                st.rerun()
            else:
                st.error("❌ Incorrect password.")
        else:
            st.warning("User not found. Click Register to create a new account.")

    if st.button("Register"):
        if not login_user or not login_pass:
            st.warning("Please fill in both fields.")
        else:
            cursor.execute("SELECT * FROM users WHERE username=%s", (login_user,))
            if cursor.fetchone():
                st.error("Username already exists.")
            else:
                add_user(login_user, login_pass)
                st.success("✅ Account created! Please log in.")
                st.rerun()
    st.stop()

st.sidebar.success(f"Logged in as {st.session_state.username}")
if st.sidebar.button("Logout"):
    st.session_state.logged_in = False
    st.session_state.username = ""
    st.session_state.role = ""
    st.session_state.cv_text = ""  
    st.rerun()

if st.session_state.role == "admin":
    st.title("🔧 Admin Dashboard")

    tab1, tab2 = st.tabs(["💼 Job Offers", "📄 Candidate Applications"])

    with tab1:
        st.header("💼 Job Offers Admin Panel")
        st.sidebar.header("🛠️ Add a New Job Offer")

        if st.session_state.get("edit_mode", False):
            edit_id = st.session_state.edit_job_id
            cursor.execute("SELECT title, description, location, contract_type, work_mode, experience_level, custom_keywords FROM jobs WHERE id = %s", (edit_id,))
            job = cursor.fetchone()
            if job:
                title, description, location, contract_type, work_mode, experience_level, custom_keywords = job
                st.subheader(f"✏️ Edit Job Offer ID {edit_id}")

                new_title = st.text_input("Title", title)
                new_desc = st.text_area("Description", description, height=150)
                new_loc = st.text_input("Location", location)
                contract_options = ["CDI", "CDD", "Internship", "PFE"]
                new_contract = st.selectbox("Contract Type", contract_options, index=contract_options.index(contract_type) if contract_type in contract_options else 0)
                mode_options = ["On-site", "Remote", "Hybrid"]
                new_mode = st.selectbox("Work Mode", mode_options, index=mode_options.index(work_mode) if work_mode in mode_options else 0)
                exp_options = ["Internship", "Junior", "Mid-Level", "Senior", "Lead"]
                new_exp = st.selectbox("Experience Level", exp_options, index=exp_options.index(experience_level) if experience_level in exp_options else 0)
                new_keywords = st.text_input("Custom Keywords", custom_keywords)

                if st.button("💾 Save Changes"):
                    cursor.execute("""
                        UPDATE jobs SET title=%s, description=%s, location=%s, contract_type=%s, 
                        work_mode=%s, experience_level=%s, custom_keywords=%s WHERE id=%s
                    """, (new_title, new_desc, new_loc, new_contract, new_mode, new_exp, new_keywords, edit_id))
                    conn.commit()
                    st.success("✅ Job updated!")
                    st.session_state.edit_mode = False
                    st.rerun()

                if st.button("❌ Cancel Edit"):
                    st.session_state.edit_mode = False
                    st.rerun()
                st.stop()

        title = st.sidebar.text_input("📌 Job Title")
        jd_input = st.sidebar.text_area("✍️ Job Description", height=150)
        location = st.sidebar.text_input("📍 Location", value="Tunis")
        contract_type = st.sidebar.selectbox("📝 Contract Type", ["CDI", "CDD", "Internship", "PFE"])
        work_mode = st.sidebar.selectbox("🏠 Work Mode", ["On-site", "Remote", "Hybrid"])
        experience = st.sidebar.selectbox("📈 Experience Level", ["Internship", "Junior", "Mid-Level", "Senior", "Lead"])

        selected_auto_tags = []
        if jd_input.strip() and len(jd_input.split()) > 5:
            suggested_keywords = list(keybert_keywords(jd_input.strip(), top_n=10))
            selected_auto_tags = st.sidebar.multiselect("✏️ Review Auto-Suggested Tags", options=sorted(suggested_keywords), default=suggested_keywords)

        if "requirements" not in st.session_state:
            st.session_state.requirements = []

        req_input = st.sidebar.text_input("➕ Add Requirement Phrase ")
        if st.sidebar.button("Add Phrase"):
            if req_input.strip():
                st.session_state.requirements.append(req_input.strip())

        st.sidebar.markdown("### 📎 Requirements Added:")
        for r in st.session_state.requirements:
            st.sidebar.markdown(f"- {r}")

        if st.sidebar.button("➕ Add Job Offer"):
            if jd_input.strip() and title.strip():
                custom_keywords = ", ".join(st.session_state.requirements)
                add_job(title.strip(), jd_input.strip(), location, contract_type, work_mode, experience, custom_keywords)
                st.sidebar.success("✅ Job added to the database!")
                st.session_state.requirements = []
                st.rerun()
            else:
                st.sidebar.warning("Please enter both a title and description.")

        st.subheader("📋 All Available Job Offers")
        jobs = get_jobs()
        if jobs:
            cols = st.columns(2)
            for idx, (job_id, title, description, posted_date, location, contract_type, work_mode, experience_level, custom_keywords) in enumerate(jobs, start=1):
                with cols[idx % 2]:
                    formatted_desc = description.replace("\n", "<br>")
                    st.markdown(f"""
                        <div style="border:1px solid #444; border-radius:10px; padding:15px; height:400px; overflow-y:auto; background:#1e1e1e; color:#eee">
                            <h4 style="color:#2b6cb0;">📌 {title}</h4>
                            <p> <b>📅 Posted:</b> {posted_date.strftime('%d/%m/%Y')}</p>
                            <p><b>📍 Location:</b> {location} </p>
                            <p><b>📝 Type:</b> {contract_type} </p>
                            <p><b>🏠 Mode:</b> {work_mode}</p>
                            <p><b>📈 Level:</b> {experience_level}</p>
                            <div style="margin-top:10px;">{formatted_desc}</div>
                            <p style="margin-top:15px; font-size:13px;"><b>⭐ Keywords:</b> {custom_keywords or 'None'}</p>
                        </div>
                    """, unsafe_allow_html=True)

                    st.markdown("<div style='margin-bottom: 30px;'></div>", unsafe_allow_html=True)

                    if st.button("✏️ Edit Job", key=f"edit_{job_id}"):
                        st.session_state.edit_mode = True
                        st.session_state.edit_job_id = job_id
                        st.rerun()

                    if st.button("🗑️ Delete Job", key=f"delete_{job_id}"):
                        delete_job(job_id)
                        st.rerun()

        else:
            st.info("No jobs available.")

    with tab2:
        st.header("📄 Candidate Applications")
        cursor.execute("SELECT id, title FROM jobs")
        jobs = cursor.fetchall()

        for job_id, title in jobs:
            with st.expander(f"📌 Job: {title}"):
                # Fetch all applications for this job
                cursor.execute("""
                    SELECT a.id, u.username, a.applied_at, a.match_score, a.cv_text
                    FROM applications a
                    JOIN users u ON a.candidate_id = u.id
                    WHERE a.job_id = %s
                    ORDER BY a.applied_at DESC
                """, (job_id,))
                applications = cursor.fetchall()

                if not applications:
                    st.info("No applications yet.")
                    continue

                best_candidate = None
                best_score = -1

                for app_id, username, applied_at, match_score, cv_text in applications:
                    st.markdown(f"#### 👤 Candidate: {username} | 📅 Applied: {applied_at.strftime('%Y-%m-%d %H:%M:%S')}")
                    st.text_area(f"CV - {username}", cv_text, height=150, key=f"cv_{app_id}")

                    st.write(f"📊 Match Score: {match_score if match_score is not None else 'Not calculated'}")

                    if st.button(f"🔄 Recalculate Match Score ({username})", key=f"recalc_{app_id}"):
                        # Get job details to re-evaluate
                        cursor.execute("SELECT description, custom_keywords FROM jobs WHERE id = %s", (job_id,))
                        job_info = cursor.fetchone()
                        if job_info:
                            job_desc, job_keywords = job_info
                            job_obj = [(None, title, job_desc, applied_at, "", "", "", "", job_keywords)]
                            scores = find_all_matches(cv_text, job_obj, top_n=1)
                            if scores:
                                new_score = scores[0]['score']
                                cursor.execute("UPDATE applications SET match_score=%s WHERE id=%s", (new_score, app_id))
                                conn.commit()
                                st.success(f"✅ Updated match score: {new_score:.2f}%")
                                st.rerun()

                    if match_score is not None and match_score > best_score:
                        best_score = match_score
                        best_candidate = (username, match_score)

                st.markdown("---")
                if best_candidate:
                    best_user, score = best_candidate
                    st.success(f"🏆 Best candidate for this job: **{best_user}** with a score of **{score:.2f}%**")
                else:
                    st.warning("❌ No match scores available yet.")

elif st.session_state.role == "candidate":
    st.title("📋 Available Job Offers")

    cursor.execute("SELECT id FROM users WHERE username=%s", (st.session_state.username,))
    user_row = cursor.fetchone()
    if user_row:
        candidate_id = user_row[0]
    else:
        st.error("User not found in the database.")
        st.stop()

    cursor.execute("SELECT cv_text FROM cvs WHERE candidate_id = %s", (candidate_id,))
    existing_cv = cursor.fetchone()

    if not existing_cv:
        uploaded_file = st.file_uploader("📄 Upload your CV (PDF or DOCX)", type=["pdf", "docx"])
        if uploaded_file:
            if uploaded_file.name.endswith(".pdf"):
                reader = PyPDF2.PdfReader(uploaded_file)
                extracted_text = " ".join(page.extract_text() or "" for page in reader.pages)
            elif uploaded_file.name.endswith(".docx"):
                extracted_text = docx2txt.process(uploaded_file)
            else:
                st.warning("Unsupported file type.")
                st.stop()

            cursor.execute("INSERT INTO cvs (candidate_id, cv_text) VALUES (%s, %s)", (candidate_id, extracted_text))
            conn.commit()
            st.success("✅ CV uploaded and saved!")
            st.rerun()
        else:
            st.info("📄 Please upload your CV to apply for jobs.")
            st.stop()
    else:
        st.success("✅ CV already uploaded.")
        with st.expander("🔍 View Uploaded CV"):
            st.text_area("Your CV", existing_cv[0], height=200)

    jobs = get_jobs()
    if not jobs:
        st.info("No job offers available.")
    else:
        for job_id, title, description, posted_date, location, contract_type, work_mode, experience_level, custom_keywords in jobs:
            formatted_description = description.replace("\n", "<br>")

            st.markdown(f"""
                <div style="border:1px solid #444; border-radius:10px; padding:15px; margin-bottom:20px;
                            background:#1e1e1e; color:#eee">
                    <h4 style="color:#2b6cb0;">📌 {title}</h4>
                    <p><b>📅 Posted:</b> {posted_date.strftime('%d/%m/%Y')}</p>
                    <p><b>📍 Location:</b> {location}</p>
                    <p><b>📝 Contract Type:</b> {contract_type}</p>
                    <p><b>🏠 Work Mode:</b> {work_mode}</p>
                    <p><b>📈 Level:</b> {experience_level}</p>
                    <div style="margin-top:10px;">{formatted_description}</div>
                    <p style="margin-top:15px; font-size:13px;"><b>⭐ Keywords:</b> {custom_keywords or 'None'}</p>
                </div>
            """, unsafe_allow_html=True)

            if st.button(f"Apply for {title}", key=f"apply_{job_id}"):
                cursor.execute("SELECT * FROM applications WHERE candidate_id=%s AND job_id=%s", (candidate_id, job_id))
                if cursor.fetchone():
                    st.info("🟡 You have already applied to this job.")
                else:
                    cursor.execute("""
                        INSERT INTO applications (candidate_id, job_id, applied_at, cv_text)
                        VALUES (%s, %s, NOW(), %s)
                    """, (candidate_id, job_id, existing_cv[0]))
                    conn.commit()
                    st.success(f"✅ You applied for {title}!")
