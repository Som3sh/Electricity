import os
import pickle
import re
from langchain.prompts import PromptTemplate
from langchain.chains import RetrievalQA
from langchain_google_genai import GoogleGenerativeAI

# --- Configuration ---
# PASTE YOUR GOOGLE API KEY INSIDE THE QUOTES
GOOGLE_API_KEY = "AIzaSyBnryt-N_CBbOmIuvOgx44xCYU542GgIAY"
VECTOR_STORE_PATH = "vector_store.pkl"

def extract_section_info(text: str) -> str:
    """
    Scans a chunk of text to find the most likely section, subsection, or part number.
    This is a best-effort extraction.
    """
    # Look for patterns like "Section 142(a)", "Section 142 (1)", or "Part X"
    match = re.search(r'(?i)\b(part\s+[IVXLCDM]+|section\s+\d+(\s*\(\s*[\w\d]+\s*\))?)\b', text)
    if match:
        # Clean up extra spaces that might be captured
        return re.sub(r'\s+', ' ', match.group(0).strip())
    
    # As a fallback, look for a numbered line at the start of the chunk, e.g., "42. (1)..."
    fallback_match = re.match(r'^\s*(\d+)\.\s*(\(\s*[\w\d]+\s*\))?', text.strip())
    if fallback_match:
        section_num = fallback_match.group(1)
        subsection = fallback_match.group(2)
        if subsection:
            # Clean up spaces in subsection, e.g. "( 1 )" -> "(1)"
            subsection_clean = ''.join(subsection.split())
            return f"Section {section_num}{subsection_clean}"
        return f"Section {section_num}"
        
    return "Context"

def select_language():
    """
    Prompts the user to select a language for the AI's responses.
    """
    languages = {
        "1": "English",
        "2": "Hindi",
        "3": "Tamil",
        "4": "Telugu",
        "5": "Bengali",
        "6": "Marathi",
        "7": "Odia"
        
    }
    print("\nPlease select a language for the assistant's responses:")
    for key, value in languages.items():
        print(f"  {key}: {value}")
    
    while True:
        choice = input("Enter the number for your choice (e.g., '1' for English): ")
        if choice in languages:
            return languages[choice]
        else:
            print("Invalid selection. Please try again.")

def main():
    """
    The main function to run the interactive query engine.
    """
    if not os.path.exists(VECTOR_STORE_PATH):
        print(f"Error: Knowledge base '{VECTOR_STORE_PATH}' not found.")
        print("Please run the 'main.py' script first to create the knowledge base.")
        return

    if GOOGLE_API_KEY == "PASTE_YOUR_API_KEY_HERE" or not GOOGLE_API_KEY:
        print("Error: Google API Key not found in the script.")
        print("Please open 'query_engine.py' and paste your API key into the GOOGLE_API_KEY variable.")
        return
        
    # --- Feature: Language Selection ---
    selected_language = select_language()
    print(f"\nAssistant will respond in {selected_language}.")

    print("\nLoading the knowledge base...")
    try:
        with open(VECTOR_STORE_PATH, "rb") as f:
            vector_store = pickle.load(f)
    except (pickle.UnpicklingError, EOFError) as e:
        print(f"Error loading the knowledge base file: {e}")
        print("The 'vector_store.pkl' file might be corrupted. Please delete it and run 'main.py' again.")
        return
    print("Knowledge base loaded successfully.")

    try:
        llm = GoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.7, google_api_key=GOOGLE_API_KEY)
    except Exception as e:
        print(f"Error initializing the Google Generative AI model: {e}")
        print("Please ensure your API key is correct and valid.")
        return

    # --- Dynamic Prompt for Multi-lingual Support ---
    prompt_template = f"""
    You are an expert AI assistant specializing in the Indian Electricity Act, 2003.
    Your goal is to help users, who are not legal experts, understand the regulations.
    Use the following retrieved context from the Act to answer the user's question.

    *** IMPORTANT INSTRUCTION: You MUST provide your final answer in the following language: {selected_language} ***

    CONTEXT:
    {{context}}

    QUESTION:
    {{question}}

    YOUR ANSWER (in {selected_language}):
    - Provide a clear, step-by-step explanation in simple language.
    - Directly address the user's scenario or question.
    - Cite the specific sections and sub-sections from the Act that support your answer (e.g., "As per Section 14...").
    - If the context is insufficient, state that you cannot find the specific information in the Act. Do not invent answers.
    """
    PROMPT = PromptTemplate(template=prompt_template, input_variables=["context", "question"])

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vector_store.as_retriever(search_k=3),
        return_source_documents=True,
        chain_type_kwargs={"prompt": PROMPT}
    )

    print("\n--- Electricity Act AI Assistant ---")
    print("Ready to answer your questions. Type 'exit' to quit.")

    while True:
        user_query = input("\nYour Question: ")
        if user_query.lower() == 'exit':
            print("Exiting assistant. Goodbye!")
            break
        if not user_query.strip():
            continue

        print("\nThinking...")
        try:
            result = qa_chain({"query": user_query})
            print("\n--- AI Assistant's Response ---")
            print(result["result"])
            print("\n--- Relevant Sources from the Act ---")
            for doc in result["source_documents"]:
                page_number = doc.metadata.get('page', -1) 
                display_page = page_number + 1 if isinstance(page_number, int) and page_number != -1 else "N/A"
                section_info = extract_section_info(doc.page_content)
                print(f"- Source: Page {display_page} (Reference: {section_info})")
            print("-----------------------------------")
        except Exception as e:
            print(f"\nAn error occurred while processing your question: {e}")
            print("This might be due to a temporary API issue. Please try again.")

if __name__ == "__main__":
    main()

