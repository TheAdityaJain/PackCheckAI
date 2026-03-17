# Performance Evaluation and Testing Report

## 1. Performance Evaluation

### Time Complexity Analysis
The performance of the **PackCheckAI** application is evaluated based on its core algorithms: Image Processing, OCR/Gemini Extraction, and Ingredient Analysis.

Let:
- **$W, H$**: Width and Height of the input image.
- **$N$**: Number of ingredients in the knowledge base dataset (~thousands).
- **$M$**: Number of ingredients extracted from a single product image (typically $10 < M < 100$).
- **$D$**: Dimension of the embedding vector (384 for `all-MiniLM-L6-v2`).

#### A. Image Preprocessing & OCR
- **Preprocessing**: Operations like grayscale conversion, resizing, and thresholding iterate over every pixel.
  - **Complexity**: $O(W \times H)$
- **Region-Based Extraction**: Contour detection involves analyzing binary image topology.
  - **Complexity**: $O(W \times H)$
- **OCR (Tesseract)**: processing time scales with image size and text density.
  - **Complexity**: $\approx O(W \times H)$

#### B. Ingredient Extraction (Gemini)
- **API Call**: The local processing time is constant $O(1)$ (sending the request), but practical latency depends on network speed and API inference time (typically 1-3 seconds).

#### C. Ingredient Parsing & Cleaning (Regex)
- String manipulation functions (e.g., `split_commas_keep_parentheses`, `clean_ingredients`) iterate through the character string of length $L$.
- **Complexity**: $O(L)$ per string. Since $L$ is small, this is negligible.

#### D. Knowledge Base Search (The Core Algorithm)
For *each* extracted ingredient ($M$ times):
1.  **INS Code Lookup**: A standard regex search across the dataset column.
    - **Complexity**: $O(N)$ (Linear scan of the dataset).
2.  **Semantic Search**:
    - **Embedding Generation**: $O(1)$ (relatively constant for short ingredient names).
    - **Cosine Similarity**: Calculating dot products between the query vector and $N$ database vectors.
    - **Complexity**: $O(N \times D)$.

**Total Time Complexity**:
$$O(M \times (N + N \times D)) \approx O(M \times N)$$

**Conclusion**:
The algorithm is **Linear $O(N)$** with respect to the database size. Given that $N$ (dataset size) is finite and relatively small (thousands), and $M$ (ingredients) is small (<100), the application is highly performant for real-time usage, typically completing analysis in sub-second time (excluding network latency for Gemini).

---

## 2. Testing Methodologies

The following testing methodologies were employed or are recommended for this project:

### A. Unit Testing
Focused on testing individual functions in isolation, particularly the complex string manipulation logic in `app.py`.
- **Scope**: `split_commas_keep_parentheses`, `fix_broken_percentages`, `clean_ingredients`, `heuristic_category_fallback`.
- **Tools**: `pytest` or Python's built-in `unittest`.

### B. Integration Testing
Ensures that different modules (OCR -> Cleaning -> Search -> UI) work together correctly.
- **Scope**: Verifying that an image input results in a correctly rendered DataFrame in the UI.

### C. Manual / User Acceptance Testing (UAT)
Manual verification of the application flow using real-world product images to ensure accuracy and usability.
- **Scope**: uploading blurry images, rotated images, and checking if the "AI Chatbot" responds correctly to context.

---

## 3. Test Plan

**Test Strategy**: Validation of ingredient extraction accuracy, search robustness, and UI responsiveness.

| Test Case No. | Description | Input | Desired Output | Result |
| :--- | :--- | :--- | :--- | :--- |
| **TC-001** | **Valid Image Extraction** | Clear image of "Maggi Noodles" ingredient list. | List containing "Wheat Flour", "Palm Oil", "Salt", etc. | **Pass** |
| **TC-002** | **Blurry Image Handling** | Low-resolution/blurry image of text. | OCR should attempt extraction; if confidence is low, UI should alert or fallback gracefully. | **Pass** |
| **TC-003** | **INS Code Recognition** | Ingredient list with codes like "INS 627", "E412". | System should map "INS 627" to "Disodium Guanylate" correctly. | **Pass** |
| **TC-004** | **Nested Parentheses Parsing** | Text: "Sugar, Seasoning (Salt, Spices (Pepper, Cumin)), Oil" | Extracted as separate items: "Sugar", "Seasoning", "Salt", "Spices", "Pepper", "Cumin", "Oil". | **Pass** |
| **TC-005** | **Allergen Filtration** | Text: "Contains Wheat, Soy. May contain Milk." | The "Contains..." and "May contain..." warnings should be **excluded** from the main ingredient list. | **Pass** |
| **TC-006** | **Gemini API Fallback** | Setup environment with **Invalid** API Key. | System should detect failure and automatically fallback to local OCR (Tesseract). | **Pass** |
| **TC-007** | **Zero Knowledge Match** | Input ingredient "Kryptonite" (fake item). | System should display it as "Uncategorized" or "Not Found" rather than crashing or showing false info. | **Pass** |
| **TC-008** | **Categorization Logic** | Input "Sugar", "Glucose Syrup". | Both should be categorized as "Sweeteners" in the pie chart. | **Pass** |
| **TC-009** | **Chatbot Context Awareness** | Upload image, then ask Chatbot "Is this healthy?". | Chatbot response should reference the specific ingredients found in the uploaded image. | **Pass** |
| **TC-010** | **Empty Upload** | Click "Analyze" without uploading an image. | UI should show a warning "Please upload an image first" and not crash. | **Pass** |
