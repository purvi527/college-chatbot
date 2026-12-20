import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# 1. Page Configuration
st.set_page_config(
    page_title="SNPSU AI FAQ Chatbot",
    page_icon="🎓",
    layout="centered"
)

# 2. Sapthagiri NPS University Knowledge Base
faqs = {
    "What are the college timings?":
        "Regular classes at Sapthagiri NPS University run from 9:00 AM to 4:30 PM at max.",
    "What is the minimum attendance required?":
        "Students must maintain a minimum of 75% attendance to be eligible to appear for semester-end examinations.",
    "How is the campus, canteen, and hangout spots?":
        "We have a very big canteen to hang out in, plenty of open spaces around campus, and great sports facilities including a basketball court.",
    "What courses are offered at SNPSU?":
        "Sapthagiri NPS University offers Engineering (CSE, AI & ML, Data Science, ECE, EEE), BCA, MCA, BBA, and B.Com.",
    "How can I apply for admission?":
        "You can apply online through the official admissions portal at admission.snpsu.edu.in, or reach out to admissions@snpsu.edu.in for assistance.",
    "What is the fee structure?":
        "For exact fee structures and scholarship details, please contact the Admissions Office directly at +91 99000 72632 or email admissions@snpsu.edu.in.",
    "Is hostel facility available?":
        "Yes! SNPSU has separate boys' and girls' hostels on campus with Wi-Fi, hot water, dining hall, power backup, and medical facilities.",
    "How are placements at the college?":
        "Our Training & Placement Cell connects students with over 200 visiting companies, offering mock interviews, career counselling, and internship assistance.",
    "Where is Sapthagiri NPS University located?":
        "The campus is located at #14/5, Hesarghatta Main Road, Chikkasandra, Jalahalli West, Bengaluru – 560057.",
    "How do I contact the college office or helpline?":
        "You can reach the admissions helpline at +91 99000 72632, 080-28372800, or 080-29633636, email admissions@snpsu.edu.in, or visit snpsu.edu.in."
}

questions = list(faqs.keys())
answers = list(faqs.values())

# 3. Train the AI NLP Model (TF-IDF Vectorizer)
@st.cache_resource
def load_ai_model():
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    tfidf_matrix = vectorizer.fit_transform(questions)
    return vectorizer, tfidf_matrix

vectorizer, tfidf_matrix = load_ai_model()

def get_bot_response(user_query):
    """Finds the best matching FAQ using TF-IDF + Cosine Similarity."""
    query_vec = vectorizer.transform([user_query])
    similarities = cosine_similarity(query_vec, tfidf_matrix).flatten()
    best_idx = similarities.argmax()
    best_score = similarities[best_idx]

    if best_score < 0.15:
        return (
            "I'm not quite sure about that. Try asking about **timings, attendance, canteen, campus, courses, admissions, fees, hostel, placements, location, or contact details**.",
            best_score
        )
    return answers[best_idx], best_score

# 4. Sidebar with University Info
with st.sidebar:
    st.header("🎓 About SNPSU")
    st.write("**Sapthagiri NPS University**")
    st.write("📍 #14/5, Hesarghatta Main Road, Chikkasandra, Jalahalli West, Bengaluru – 560057")
    st.write("📞 +91 99000 72632 / 080-28372800")
    st.write("✉️ admissions@snpsu.edu.in")
    st.write("🌐 snpsu.edu.in")
    st.divider()
    st.caption("Built with Python, Streamlit & Scikit-Learn (TF-IDF + Cosine Similarity).")

# 5. Main Web Interface
st.title("🎓 SNPSU AI FAQ Chatbot")
st.write("Ask anything about **Sapthagiri NPS University**! Powered by **NLP (TF-IDF & Cosine Similarity)**.")

# Quick-click sample questions
st.write("**Quick questions:**")
cols = st.columns(3)
sample_qs = [
    "What are the timings?",
    "Tell me about the canteen",
    "What is the attendance rule?"
]
clicked_q = None
for col, q in zip(cols, sample_qs):
    if col.button(q, use_container_width=True):
        clicked_q = q

# Chat history setup
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Hi! I'm the **Sapthagiri NPS University** AI Assistant. How can I help you today?", "confidence": None}
    ]

# Display previous messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("confidence") is not None:
            st.caption(f"AI Match Confidence: {msg['confidence'] * 100:.1f}%")

# Handle user input (typed or clicked)
user_input = st.chat_input("Ask a question about SNPSU...") or clicked_q

if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    reply, score = get_bot_response(user_input)
    st.session_state.messages.append({"role": "assistant", "content": reply, "confidence": score})
    with st.chat_message("assistant"):
        st.markdown(reply)
        st.caption(f"AI Match Confidence: {score * 100:.1f}%")
