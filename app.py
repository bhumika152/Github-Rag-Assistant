"""
GitHub Repository Q&A System using RAG
Main Streamlit Application
"""
import streamlit as st
from pathlib import Path
import time
from core.github_handler import GitHubHandler
from core.code_parser import CodeParser
from core.retriever import RAGRetriever
from llm.gemini_client import GeminiClient
from utils.logger import logger
from config.settings import Settings

# Page configuration
st.set_page_config(
    page_title="GitHub RAG Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #666;
        text-align: center;
        margin-bottom: 2rem;
    }
    .stAlert {
        margin-top: 1rem;
    }
    .file-reference {
        background-color: #f0f2f6;
        padding: 0.5rem;
        border-radius: 0.3rem;
        margin: 0.3rem 0;
        font-family: monospace;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
def init_session_state():
    """Initialize session state variables"""
    if 'retriever' not in st.session_state:
        st.session_state.retriever = None
    if 'repo_info' not in st.session_state:
        st.session_state.repo_info = None
    if 'chat_history' not in st.session_state:
        st.session_state.chat_history = []
    if 'indexed' not in st.session_state:
        st.session_state.indexed = False

init_session_state()

# Header
st.markdown('<div class="main-header">🤖 GitHub RAG Assistant</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Intelligent Code Repository Analysis with Retrieval-Augmented Generation</div>', unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.header("⚙️ Configuration")
    
    # API Key status
    if Settings.GEMINI_API_KEY:
        st.success("✅ Gemini API Key Configured")
    else:
        st.error("❌ Gemini API Key Missing")
        st.info("Add GEMINI_API_KEY to your .env file")
    
    if Settings.GITHUB_TOKEN:
        st.success("✅ GitHub Token Configured")
    else:
        st.warning("⚠️ GitHub Token Missing (Private repos won't work)")
    
    st.divider()
    
    # Repository input
    st.subheader("📂 Repository Setup")
    repo_url = st.text_input(
        "GitHub Repository URL",
        placeholder="https://github.com/owner/repo or owner/repo",
        help="Enter full URL or just owner/repo"
    )
    
    force_fresh = st.checkbox("Force fresh clone", value=False)
    
    index_button = st.button("🔍 Clone & Index Repository", use_container_width=True, type="primary")
    
    if index_button and repo_url:
        with st.spinner("Processing repository..."):
            try:
                # Step 1: Clone repository
                st.info("📥 Cloning repository...")
                github_handler = GitHubHandler()
                repo_path = github_handler.clone_repository(repo_url, force_fresh)
                repo_info = github_handler.get_repository_info(repo_path)
                
                # Step 2: Parse code
                st.info("📄 Parsing code files...")
                code_parser = CodeParser()
                documents = code_parser.parse_repository(repo_path)
                
                if not documents:
                    st.error("No processable files found in repository")
                    st.stop()
                
                # Step 3: Build vector index
                st.info("🧠 Building vector index...")
                retriever = RAGRetriever()
                retriever.build_index(documents)
                
                # Save to session state
                st.session_state.retriever = retriever
                st.session_state.repo_info = repo_info
                st.session_state.indexed = True
                st.session_state.chat_history = []
                
                st.success(f"✅ Indexed {len(documents)} code chunks from repository!")
                st.rerun()
                
            except Exception as e:
                st.error(f"Error: {str(e)}")
                logger.error(f"Repository indexing failed: {e}")
    
    # Repository info display
    if st.session_state.indexed and st.session_state.repo_info:
        st.divider()
        st.subheader("📊 Repository Info")
        info = st.session_state.repo_info
        st.text(f"Path: {Path(info['path']).name}")
        st.text(f"Branch: {info.get('branch', 'N/A')}")
        st.text(f"Commit: {info.get('commit', 'N/A')}")
        
        if st.button("🗑️ Clear Index", use_container_width=True):
            st.session_state.retriever = None
            st.session_state.repo_info = None
            st.session_state.indexed = False
            st.session_state.chat_history = []
            st.rerun()
    
    st.divider()
    
    # Settings
    st.subheader("🎛️ Query Settings")
    top_k = st.slider("Number of results", 1, 10, Settings.TOP_K_RESULTS)
    
    st.divider()
    st.caption("Built with Streamlit, Gemini 2.0, and FAISS")

# Main content area
if not st.session_state.indexed:
    # Welcome screen
    st.info("👈 Enter a GitHub repository URL in the sidebar to get started")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("### 🔍 Intelligent Search")
        st.write("Ask natural language questions about code structure, logic, and functionality")
    
    with col2:
        st.markdown("### 📚 Context-Aware")
        st.write("Get answers grounded in actual repository code with file references")
    
    with col3:
        st.markdown("### 🚀 Fast & Accurate")
        st.write("Vector similarity search with Google Gemini 2.0 Flash")
    
    st.divider()
    
    # Example queries
    st.markdown("### 💡 Example Questions")
    examples = [
        "Which file handles user authentication?",
        "How does the application connect to the database?",
        "What is the main entry point of this application?",
        "Which files implement the API endpoints?",
        "How is error handling implemented?",
        "What testing frameworks are used?"
    ]
    
    for example in examples:
        st.markdown(f"- {example}")

else:
    # Chat interface
    st.markdown("### 💬 Ask Questions About Your Repository")
    
    # Display chat history
    for message in st.session_state.chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
    
    # Query input
    query = st.chat_input("Ask a question about the repository...")
    
    if query:
        # Add user message to chat
        st.session_state.chat_history.append({"role": "user", "content": query})
        
        with st.chat_message("user"):
            st.markdown(query)
        
        # Generate response
        with st.chat_message("assistant"):
            with st.spinner("Searching repository and generating answer..."):
                try:
                    # Retrieve relevant context
                    retriever = st.session_state.retriever
                    results = retriever.retrieve(query, top_k=top_k)
                    
                    if not results:
                        response = "I couldn't find relevant information in the repository to answer your question."
                    else:
                        # Get context
                        context = retriever.get_context_for_query(query, top_k=top_k)
                        
                        # Generate answer with Gemini
                        gemini_client = GeminiClient()
                        response = gemini_client.generate_answer(query, context)
                        
                        # Add file references
                        referenced_files = set()
                        for doc, score in results:
                            referenced_files.add(doc.file_path)
                        
                        if referenced_files:
                            response += "\n\n**📁 Referenced Files:**\n"
                            for file in sorted(referenced_files):
                                response += f"\n- `{file}`"
                    
                    st.markdown(response)
                    
                    # Add assistant response to chat
                    st.session_state.chat_history.append({"role": "assistant", "content": response})
                    
                except Exception as e:
                    error_msg = f"Error generating answer: {str(e)}"
                    st.error(error_msg)
                    logger.error(error_msg)
    
    # Additional controls
    st.divider()
    
    col1, col2 = st.columns([3, 1])
    
    with col1:
        if st.button("🔄 Clear Chat History"):
            st.session_state.chat_history = []
            st.rerun()
    
    with col2:
        if st.button("📊 Show Stats"):
            if st.session_state.retriever:
                num_docs = len(st.session_state.retriever.documents)
                st.info(f"Total indexed chunks: {num_docs}")

# Footer
st.divider()
st.caption("GitHub RAG Assistant | Powered by Streamlit, Google Gemini 2.0 Flash, Sentence Transformers & FAISS")