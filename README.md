# PackCheckAI 🌿

PackCheckAI is an intelligent food ingredient analyzer that helps you understand what's in your food. By simply uploading a photo of a product's ingredient list, the application extracts the text, identifies each ingredient, and provides a detailed health analysis using AI and a comprehensive knowledge base.

## 🚀 Key Features

*   **📸 Smart Ingredient Extraction**:
    *   **Gemini Vision AI**: High-accuracy extraction using Google's Gemini Pro Vision model (Recommended).
    *   **OCR Fallback**: robust local optical character recognition using Tesseract for offline capabilities.
*   **🔍 Intelligent Analysis**:
    *   Semantic search using `sentence-transformers` identifies ingredients even with slight spelling variations.
    *   Categorizes ingredients into groups like "Sweeteners", "Preservatives", "Fats & Oils", etc.
*   **📊 Interactive Visualizations**:
    *   Dynamic pie charts and color-coded "Ingredient Cards" for easy understanding.
    *   Confident levels for ingredient identification.
*   **🤖 AI Health Chatbot**:
    *   Ask questions about the analyzed product (e.g., "Is this suitable for diabetics?", "Are there any hidden sugars?") and get AI-powered answers based on the specific ingredients found.
*   **🌑 Modern UI**:
    *   Sleek, responsive dark-mode interface built with Streamlit.

## 🛠️ Prerequisites

Before you begin, ensure you have the following installed:

1.  **Python 3.8+**
2.  **Tesseract OCR Engine**:
    *   **Windows**: Download and install from [UB-Mannheim/tesseract](https://github.com/UB-Mannheim/tesseract/wiki).
    *   **Linux**: `sudo apt install tesseract-ocr`
    *   **Mac**: `brew install tesseract`
    *   *Note: Update the `pytesseract.pytesseract.tesseract_cmd` path in `app.py` if your installation path differs from the default.*

## 📦 Installation

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/TheAdityaJain/PackCheckAI.git
    cd PackCheckAI
    ```

2.  **Create and activate a virtual environment (Recommended):**
    ```bash
    python -m venv venv
    # Windows
    venv\Scripts\activate
    # macOS/Linux
    source venv/bin/activate
    ```

3.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

## ⚙️ Configuration

1.  **Google Gemini API Key**:
    *   Obtain your API key from [Google AI Studio](https://aistudio.google.com/).
    *   Create a `.env` file in the root directory and add your key:
        ```env
        GEMINI_API_KEY=your_api_key_here
        # Optional: Custom path to Tesseract (if not in PATH)
        # TESSERACT_PATH=C:\Path\To\tesseract.exe
        ```
    *   *Alternatively, you can paste the key directly into the application sidebar when running.*

2.  **Dataset**:
    *   Ensure `Ingredients_Dataset.csv` is in the project root directory. This acts as the knowledge base for ingredient analysis.

## ▶️ Usage

1.  **Run the application:**
    ```bash
    streamlit run app.py
    ```

2.  **Using the App**:
    *   **Upload**: Click "Browse files" to upload an image of a food ingredient label.
    *   **Analyze**: The app will automatically extract and analyze the ingredients.
    *   **Explore**:
        *   View the "Ingredient Cards" for detailed info on each item.
        *   Check the "Composition" chart for a breakdown of categories.
    *   **Chat**: Use the "Chat with your Food" section to ask specific health questions about the product.

## 📂 Project Structure

*   `app.py`: Main Streamlit application containing UI, logic, and AI integration.
*   `ingredients_Dataset (1).csv`: Database of ingredients with categories and health descriptions.
*   `requirements.txt`: Python package dependencies.
*   `Performance_Evaluation_Report.md`: Technical report on algorithm performance and complexity.

## 🧪 Testing

The project includes various testing methodologies as detailed in the `Performance_Evaluation_Report.md`:
*   **Unit Tests**: For string parsing and cleaning functions.
*   **Integration Tests**: Verifying the flow from Image -> OCR -> Analysis -> UI.
*   **Manual Testing**: Validated against various real-world product labels (blurred, rotated, complex lists).

## 📄 License

[MIT License](LICENSE) (or specify your license)
