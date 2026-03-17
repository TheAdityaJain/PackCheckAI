import io
import re
import cv2
import pytesseract
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image


import os
import google.generativeai as genai
from dotenv import load_dotenv
import matplotlib.pyplot as plt
import difflib
import plotly.express as px

from collections import Counter
import logging

# --- Logging Configuration ---
# Suppress HuggingFace symlink warning (must be set before importing transformers)
import os
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger(__name__)

# Suppress noisy external logs
logging.getLogger('PIL').setLevel(logging.WARNING)
logging.getLogger('absl').setLevel(logging.WARNING)
logging.getLogger('urllib3').setLevel(logging.WARNING)
logging.getLogger('matplotlib').setLevel(logging.WARNING)

logger.info("🚀 PackCheckAI Application Started")
# Update this path as needed for your Tesseract installation
# Try to get path from environment variable, otherwise fall back to common defaults or PATH
tesseract_path = os.getenv("TESSERACT_PATH")
if tesseract_path:
    pytesseract.pytesseract.tesseract_cmd = tesseract_path
else:
    # If on Windows, try default install location if not in PATH
    if os.name == 'nt':
        default_path = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
        if os.path.exists(default_path):
             pytesseract.pytesseract.tesseract_cmd = default_path
        else:
            # Last ditch effort: hope it's in the system PATH
            # If not, pytesseract will raise an error when called
            pass

# ========================================
# 🔒 HIDDEN CONFIGURATION (For Production)
# ========================================
# Toggle extraction method: 
# - True = Use Gemini Vision AI (accurate, recommended)
# - False = Use OCR method (for demonstration)
USE_GEMINI_EXTRACTION = True  # <-- Set to True for better accuracy
# ========================================

# --- Page Configuration ---
st.set_page_config(
    page_title="PackCheckAI 🌿",
    page_icon="🍀",
    layout="wide",
    initial_sidebar_state="expanded"
)


# container for ingredients extracted during a session
analyzed_ingredients = []

# --- Dark Theme & Custom Styling ---
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600;700&display=swap');

/* Default Font Strategy that doesn't break icons */
html, body, [class*="css"] {
    font-family: 'Poppins', sans-serif; 
}

/* Fix for Material Icons (Streamlit uses these for arrows, etc.) */
/* This specifically prevents the global font from overriding icon fonts */
i, .material-icons {
    font-family: 'Material Icons' !important;
}

.stApp { 
    background-color: #0e1117; /* Clean dark background */
    color: #e0e0e0;
}

/* Main Title */
h1 { 
    font-weight: 700; 
    color: #00ff88 !important;
    text-shadow: 0 0 10px rgba(0, 255, 136, 0.2);
    letter-spacing: 1px;
}

h2, h3 { 
    color: #00e6ac !important;
    font-weight: 600;
}

/* Buttons */
.stButton>button { 
    border-radius: 20px; 
    padding: 0.5em 1.5em; 
    border: none; 
    background: #00e6ac;
    color: #000; 
    font-weight: 600; 
    transition: all 0.2s ease;
}
.stButton>button:hover { 
    background: #00ff88;
    transform: scale(1.02);
}

/* Ingredient Grid - 3 Columns Enforced */
.ingredient-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr); /* Force 3 equal columns */
    gap: 40px; /* Increased gap */
    margin-top: 30px;
}

/* Responsive Breakpoints */
@media (max-width: 1000px) {
    .ingredient-grid {
        grid-template-columns: repeat(2, 1fr); /* 2 columns on medium screens */
    }
}
@media (max-width: 600px) {
    .ingredient-grid {
        grid-template-columns: 1fr; /* 1 column on mobile */
    }
}

/* Ingredient Tile Card */
details.ingredient-tile-dropdown {
    background: #1e2329;
    border: 1px solid rgba(255, 255, 255, 0.05);
    border-radius: 12px;
    margin-bottom: 20px; /* Added gap as requested */
    overflow: hidden;
    transition: border-color 0.2s;
    
    
}

details.ingredient-tile-dropdown:hover {
    border-color: #00e6ac;
}

summary.tile-header {
    padding: 15px;
    cursor: pointer;
    list-style: none; /* Removes default triangle */
    display: flex;
    justify-content: space-between;
    align-items: center;
    position: relative;
}

/* Custom expander marker */
summary.tile-header::after {
    content: '+'; 
    font-weight: bold;
    color: #00e6ac;
    font-size: 1.2rem;
    transition: transform 0.2s;
}

details[open] summary.tile-header::after {
    transform: rotate(45deg);
    color: #ff6b6b;
}

summary.tile-header::-webkit-details-marker {
    display: none; /* Hide default chrome marker */
}

/* Tile Content */
.tile-name {
    font-weight: 700;
    font-size: 1.1em;
    color: #fff;
    margin-top: 5px;
    line-height: 1.2;
}

.tile-matched {
    font-size: 0.8em;
    color: #888;
    margin-top: 2px;
}

.tile-content {
    padding: 0 15px 15px 15px;
    border-top: 1px solid rgba(255, 255, 255, 0.05);
    background: #16191d;
    font-size: 0.9em;
}

.tile-section { margin-top: 12px; }
.tile-section-title {
    color: #00e6ac;
    font-size: 0.8em;
    text-transform: uppercase;
    font-weight: 600;
    margin-bottom: 4px;
}
.tile-section-text { color: #ccc; line-height: 1.4; }

/* Confidence Badges */
.confidence-badge {
    padding: 2px 8px;
    border-radius: 4px;
    font-size: 0.7em;
    font-weight: bold;
    text-transform: uppercase;
    display: inline-block;
}
.confidence-badge.high { background: rgba(0, 255, 136, 0.15); color: #00ff88; }
.confidence-badge.medium { background: rgba(255, 193, 7, 0.15); color: #ffc107; }
.confidence-badge.low { background: rgba(244, 67, 54, 0.15); color: #ff5252; }

/* Clean Expanders (Built-in Streamlit) */
div[data-testid="stExpander"] {
    background-color: transparent !important;
    border: 1px solid rgba(255, 255, 255, 0.1);
    border-radius: 8px;
}

/* Not Found Card */
.ingredient-card-not-found-new {
    background: #2a1f1f;
    border: 1px solid #ff5252;
    border-radius: 12px;
    padding: 15px;
    color: #ffcccc;
}

</style>

""", unsafe_allow_html=True)

# Load environment variables (optional)
load_dotenv()

# ----------------- Chatbot helper (Gemini-only) -----------------

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY") # Load from .env file

# ✅ UPDATED: Used a model name that was found in your list
GEMINI_DEFAULT_MODEL = "gemini-2.5-flash" 

def gemini_chat(message: str, model: str = GEMINI_DEFAULT_MODEL, api_key: str = None, context_text: str = None) -> str:
    """
    Send a message to Google's Generative API (Gemini) using the official SDK.
    """
    session_key = st.session_state.get('GEMINI_API_KEY', '') if hasattr(st, 'session_state') else ''
    final_key = api_key or session_key or GEMINI_API_KEY
    
    if not final_key or "AIza" not in final_key:
        return "⚠️ Please paste your Gemini API Key in the code (line 74) or in the box above."

    try:
        genai.configure(api_key=final_key)
        model_instance = genai.GenerativeModel(model)
        
        if context_text:
            final_prompt = f"Context (Ingredients List): {context_text}\n\nUser Question: {message}"
        else:
            final_prompt = message

        response = model_instance.generate_content(final_prompt)
        return response.text
        
    except Exception as e:
        return f"❌ Gemini Error: {str(e)}"

def extract_ingredients_with_gemini(image, api_key: str = None) -> list:
    """
    🔒 HIDDEN EXTRACTION METHOD
    Extract ingredients from product image using Gemini Vision API.
    Returns: List of ingredient strings
    """
    session_key = st.session_state.get('GEMINI_API_KEY', '') if hasattr(st, 'session_state') else ''
    final_key = api_key or session_key or GEMINI_API_KEY
    
    if not final_key or "AIza" not in final_key:
        # Fallback to OCR if no API key
        return []
    
    try:
        genai.configure(api_key=final_key)
        
        # Use Gemini Vision model (gemini-1.5-flash supports vision)
        vision_model = genai.GenerativeModel('gemini-2.5-flash')
        
        # Convert PIL image to bytes
        
        img_byte_arr = io.BytesIO()
        image.save(img_byte_arr, format='PNG')
        img_byte_arr.seek(0)
        
        # Create prompt for ingredient extraction
        prompt = """
        Analyze this food product label image and extract ALL ingredients listed.
        
        IMPORTANT RULES:
        1. Extract ONLY the ingredients (ignore nutritional info, allergens, brand names)
        2. Return each ingredient as a separate item
        3. Preserve percentages if shown (e.g., "Sugar (20%)")
        4. Split compound ingredients (e.g., "Salt and Pepper" → "Salt", "Pepper")
        5. Remove marketing text, instructions, or allergen warnings
        6. Format: Return ONLY a comma-separated list, nothing else
        
        Example output format: Wheat Flour, Sugar, Palm Oil, Salt, Baking Powder
        """
        
        # Send image and prompt to Gemini
        response = vision_model.generate_content([prompt, image])
        
        # Parse response text into list
        extracted_text = response.text.strip()
        
        # Split by commas and clean
        ingredients = [ing.strip() for ing in extracted_text.split(',')]
        ingredients = [ing for ing in ingredients if ing and len(ing) > 2]
        
        return ingredients
        
    except Exception as e:
        # Silently fail and return empty (will fallback to OCR)
        print(f"Gemini extraction failed: {e}")
        return []

def get_chat_response(message: str, df, model, embeddings, provider: str = 'gemini', context_text: str = None) -> str:
    """Route to Gemini with knowledge base search.
    
    Searches the CSV knowledge base first, then appends results to context for Gemini.
    """
    # Search knowledge base for relevant information
    kb_info = search_knowledge_base(message, df, model, embeddings)
    
    # Append KB info to context if found
    if kb_info:
        if context_text:
            enhanced_context = f"{context_text}\n\n{kb_info}"
        else:
            enhanced_context = kb_info
    else:
        enhanced_context = context_text
    
    # Call Gemini with enhanced context
    session_key = st.session_state.get('GEMINI_API_KEY', '') if hasattr(st, 'session_state') else ''
    return gemini_chat(message, model=GEMINI_DEFAULT_MODEL, api_key=session_key or GEMINI_API_KEY, context_text=enhanced_context)

# ---------- Caching Models and Data for Performance ----------

@st.cache_resource
def load_model():
    """Loads the SentenceTransformer model once and caches it as a resource."""
    # Lazy import to speed up initial app startup
    from sentence_transformers import SentenceTransformer
    
    # Try loading from local cache first to avoid "installing/downloading" delays
    try:
        return SentenceTransformer("all-MiniLM-L6-v2", local_files_only=True)
    except Exception:
        # Fallback to downloading if not found locally
        return SentenceTransformer("all-MiniLM-L6-v2")

@st.cache_data
def load_data_and_embeddings(_model):
    """Loads the dataset and creates embeddings."""
    try:
        # Try local first, then absolute path fallback for "make it run" mode
        try:
            df = pd.read_csv("Ingredients_Dataset.csv")
        except FileNotFoundError:
            # Fallback to the user's project directory if running from scratch
            df = pd.read_csv(r"D:\Coding\Project\Capstone\Ingredients_Dataset.csv")

        df.columns = df.columns.str.strip()
        df = df.dropna(subset=["Ingredient Name"])
        df["Ingredient_normalized"] = df["Ingredient Name"].astype(str).str.lower().str.strip()
        df["INS Code"] = df["INS Code"].astype(str).str.lower().str.strip()
        
        ingredient_embeddings = _model.encode(df["Ingredient_normalized"].tolist(), convert_to_tensor=True)
        return df, ingredient_embeddings
    except Exception as e:
        # Graceful fallback if CSV is missing
        return pd.DataFrame(), None

# ---------- Processing Functions ----------

HEADING_PATTERNS = [
    r'^\s*ingredients\b[:\-]?', r'^\s*ingredient\b[:\-]?',
    r'^\s*noodles\b[:\-]?', r'^\s*masala\b[:\-]?',
    r'^\s*contains\b[:\-]?', r'^\s*contents\b[:\-]?'
]
HEADING_RE = re.compile('|'.join(HEADING_PATTERNS), re.IGNORECASE)

STOP_PATTERNS = [
    r'\ballergen\b', r'\bmay contain\b',
    r'\bserve\b', r'\bmade with\b',
    r'\bmade from\b', r'\bbrand\b'
]
STOP_RE = re.compile('|'.join(STOP_PATTERNS), re.IGNORECASE)

def fix_broken_percentages(text):
    return re.sub(r'(\d+)[\s\n]+(\d+%)', r'\1.\2', text)

def split_commas_keep_parentheses(s):
    parts, cur, depth = [], [], 0
    for i, ch in enumerate(s):
        if ch == '(': depth += 1
        elif ch == ')': depth = max(0, depth - 1)
        if ch == ',' and depth == 0:
            prev_char = s[i-1] if i > 0 else ''
            next_char = s[i+1] if i+1 < len(s) else ''
            if prev_char.isdigit() and next_char.isdigit():
                cur.append('.')
            else:
                part = ''.join(cur).strip()
                if part: parts.append(part)
                cur = []
        else:
            cur.append(ch)
    last = ''.join(cur).strip()
    if last: parts.append(last)
    return parts

def clean_line_for_stop(line):
    line = re.sub(r'©.*', '', line)
    return line.strip()

def cleanse_ingredient_item(item):
    item = item.strip()
    item = re.sub(r'^[\-\u2022\*]+\s*', '', item)
    item = re.sub(r'\s{2,}', ' ', item)
    return item

def preprocess_for_ocr(img):
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    scale = max(1, int(1000.0 / max(h, w)))
    if scale > 1:
        gray = cv2.resize(gray, (w * scale, h * scale), interpolation=cv2.INTER_LINEAR)
    gray = cv2.bilateralFilter(gray, 9, 75, 75)
    th = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 15, 6)
    return th

def ocr_get_lines(img):
    config = '--psm 6'
    data = pytesseract.image_to_data(img, output_type=pytesseract.Output.DICT, config=config)
    n, lines = len(data['level']), {}
    for i in range(n):
        txt = data['text'][i].strip()
        if not txt: continue
        line_num = (data['block_num'][i], data['par_num'][i], data['line_num'][i])
        if line_num not in lines: lines[line_num] = []
        lines[line_num].append((data['left'][i], txt))
    sorted_lines = []
    for key in sorted(lines.keys()):
        words_sorted = [w for _, w in sorted(lines[key], key=lambda x: x[0])]
        sorted_lines.append(' '.join(words_sorted).strip())
    return sorted_lines

def extract_sections_from_lines(lines):
    items = []
    for i, line in enumerate(lines):
        if HEADING_RE.search(line):
            content_lines = []
            for j in range(i+1, len(lines)):
                l = lines[j].strip()
                if not l: continue
                if HEADING_RE.search(l) or STOP_RE.search(l): break
                content_lines.append(clean_line_for_stop(l))
            if not content_lines:
                m = re.split(r'ingredients[:\-]?', line, flags=re.IGNORECASE)
                if len(m) > 1: content_lines = [m[1].strip()]
            full_text = ' '.join(content_lines).strip()
            if not full_text: continue
            full_text = fix_broken_percentages(full_text)
            stop_m = STOP_RE.search(full_text)
            if stop_m: full_text = full_text[:stop_m.start()].strip()
            raw_items = split_commas_keep_parentheses(full_text)
            for it in raw_items:
                it2 = cleanse_ingredient_item(it)
                if it2: items.append(it2)
    return items

def region_based_extraction(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 15)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    dilated = cv2.dilate(thresh, kernel, iterations=2)
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidate_blocks, keywords = [], ["ingredient", "ingredients", "composition", "contents"]
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if w > 40 and h > 15:
            roi = gray[y:y+h, x:x+w]
            text = pytesseract.image_to_string(roi, config="--oem 3 --psm 4")
            text_clean = re.sub(r'[^a-zA-Z0-9,().% \-\n]', ' ', text).strip()
            text_clean = fix_broken_percentages(text_clean)
            if len(text_clean) > 15:
                score = text_clean.count(",") + len(text_clean) / 50
                if any(kw in text_clean.lower() for kw in keywords): score += 5
                candidate_blocks.append((score, text_clean, (x,y,w,h)))
    candidate_blocks = sorted(candidate_blocks, key=lambda x: x[2][1])
    ingredient_texts = [blk[1] for blk in candidate_blocks if blk[0] > 1]
    merged_ingredients = " ".join(ingredient_texts)
    raw_items = split_commas_keep_parentheses(merged_ingredients)
    return [cleanse_ingredient_item(it) for it in raw_items if it.strip()]

def split_concatenated_items(item):
    parts = []
    for p in re.split(r'\.\s+', item):
        p = p.strip(" .")
        if p: parts.append(p)
    return parts

def split_and_items(item):
    # Replace " and " with ", " to treat it as a separator
    if " and " in item.lower():
        # Case-insensitive split on " and "
        parts = re.split(r'\s+and\s+', item, flags=re.IGNORECASE)
        parts = [p.strip(" .,") for p in parts if p.strip()]
        if len(parts) > 1: 
            return parts
    return [item]

def split_commas_keep_brackets(s: str):
    parts, cur, stack = [], [], []
    bracket_pairs, opening = {')': '(', '}': '{', ']': '['}, {'(', '{', '['}
    for i, ch in enumerate(s):
        if ch in opening: stack.append(ch)
        elif ch in bracket_pairs:
            if stack and stack[-1] == bracket_pairs[ch]: stack.pop()
        if ch == ',' and not stack:
            part = ''.join(cur).strip()
            if part: parts.append(part)
            cur = []
        else:
            cur.append(ch)
    last = ''.join(cur).strip()
    if last: parts.append(last)
    return parts

def find_top_level_groups(s):
    stack, groups = [], []
    bracket_pairs, opening = {')': '(', '}': '{', ']': '['}, {'(', '{', '['}
    closing = set(bracket_pairs.keys())
    for i, ch in enumerate(s):
        if ch in opening: stack.append((ch, i))
        elif ch in closing:
            if stack and stack[-1][0] == bracket_pairs[ch]:
                _, start = stack.pop()
                if not stack: groups.append((start, i))
    return groups

def expand_base_with_nested(item: str):
    item = item.strip()
    groups = find_top_level_groups(item)
    if len(groups) >= 2:
        start, end = groups[-1]
        base, inside = item[:start].strip(), item[start+1:end].strip()
        expanded = [base] + [x.strip() for x in split_commas_keep_brackets(inside) if x.strip()]
        return expanded
    return [item]

def expand_nested_items(items):
    expanded = []
    for item in items:
        for part in split_concatenated_items(item):
            for subpart in split_and_items(part):
                for ep in expand_base_with_nested(subpart):
                    expanded.append(ep)
    return expanded

def normalize_brackets(text):
    return text.replace("}", ")").replace("]", ")").replace("{", "(").replace("[", "(")

def split_commas_outside_parentheses(s):
    parts, cur, depth = [], [], 0
    for ch in s:
        if ch == '(': depth += 1
        elif ch == ')': depth = max(0, depth - 1)
        if ch == ',' and depth == 0:
            part = ''.join(cur).strip()
            if part: parts.append(part)
            cur = []
        else:
            cur.append(ch)
    last = ''.join(cur).strip()
    if last: parts.append(last)
    return parts

def is_valid_ingredient(text):
    text = text.strip()
    if not text: return False
    if not re.search(r'[a-zA-Z]', text): return False
    if len(text) < 3 and text.lower() not in {"oil", "nut", "gum"}: return False
    letters = sum(c.isalpha() for c in text)
    total = len(text)
    if total > 0 and letters / total < 0.4: return False
    return True

def clean_ingredients(raw_ingredients):
    cleaned = []
    for item in raw_ingredients:
        it = normalize_brackets(item.strip())
        it = re.sub(r'^\s*ingredients?\s*[:-]?\s*', '', it, flags=re.IGNORECASE)
        it = it.replace("\n", " ").replace("  ", " ")
        if re.search(r'\ballergen\b|\bmay contain\b', it, re.IGNORECASE): continue
        parts = split_commas_outside_parentheses(it)
        for p in parts:
            p = p.strip(" .")
            if not p: continue
            if is_valid_ingredient(p): cleaned.append(p)
    final, seen = [], set()
    for it in cleaned:
        norm = it.lower()
        if norm not in seen:
            final.append(it)
            seen.add(norm)
    return final

# /-----------------------------------------------------\
# |         INGREDIENT CATEGORIZATION VISUALIZATION     |
# \-----------------------------------------------------/

def heuristic_category_fallback(ingredient_name):
    """Fallback classifier based on keywords."""
    name = ingredient_name.lower()
    keywords = {
        'sugar': 'Sweetener', 'syrup': 'Sweetener', 'glucose': 'Sweetener', 'dextrose': 'Sweetener', 'sucrose': 'Sweetener',
        'oil': 'Fat/Oil', 'fat': 'Fat/Oil', 'butter': 'Fat/Oil', 'margarine': 'Fat/Oil',
        'acid': 'Acidity Regulator', 'citrate': 'Acidity Regulator', 'conservator': 'Preservative', 'benzoate': 'Preservative',
        'color': 'Colour', 'colour': 'Colour', 'lake': 'Colour', 'yellow': 'Colour', 'red': 'Colour', 'blue': 'Colour',
        'flavour': 'Flavouring', 'flavor': 'Flavouring', 'vanilla': 'Flavouring',
        'gum': 'Thickener', 'starch': 'Thickener', 'pectin': 'Thickener',
        'flour': 'Cereal/Grain', 'wheat': 'Cereal/Grain', 'maida': 'Cereal/Grain', 'rice': 'Cereal/Grain',
        'salt': 'Salt', 'sodium': 'Salt',
        'water': 'Liquid',
        'cocoa': 'Cocoa', 'chocolate': 'Cocoa',
        'milk': 'Dairy', 'whey': 'Dairy', 'cheese': 'Dairy',
        'soy': 'Legume', 'lecithin': 'Emulsifier'
    }
    for k, v in keywords.items():
        if k in name:
            return v
    return "Uncategorized"

def get_category_from_match(info, df):
    """Get category using the already matched ingredient from analysis."""
    # 1. Try to use the matched ingredient from the Knowledge Base (High Loyalty)
    matched_name = info.get('Matched Ingredient', '')
    if matched_name and matched_name != "Not Found in Dataset":
        # Look up category in DF using the matched name
        row = df[df['Ingredient_normalized'] == matched_name.lower().strip()]
        if not row.empty and 'Category' in row.columns:
            cat = row['Category'].iloc[0]
            if isinstance(cat, str) and len(cat) > 2:
                return cat
    
    # 2. If no KB match, use Heuristics on the raw name
    return heuristic_category_fallback(info.get('Ingredient', ''))

def normalize_category(raw_category):
    """Normalize detailed categories into broader groups for cleaner visualization."""
    c = str(raw_category).lower().strip()
    
    if 'sugar' in c or 'sweet' in c or 'syrup' in c or 'glucose' in c: return "Sweeteners"
    if 'oil' in c or 'fat' in c or 'butter' in c or 'margarine' in c or 'shortening' in c: return "Fats & Oils"
    if 'flour' in c or 'wheat' in c or 'grain' in c or 'cereal' in c or 'starch' in c or 'suji' in c or 'maida' in c: return "Grains & Starches"
    if 'milk' in c or 'dairy' in c or 'whey' in c or 'cheese' in c or 'curd' in c: return "Dairy"
    if 'salt' in c or 'sodium' in c or 'iodised' in c: return "Salt & Sodium"
    if 'preservative' in c or 'antioxidant' in c: return "Preservatives"
    if 'color' in c or 'colour' in c: return "Colours"
    if 'flavor' in c or 'flavour' in c: return "Flavours"
    if 'emulsifier' in c or 'stabilizer' in c or 'thickener' in c or 'gum' in c or 'agent' in c: return "Texture Agents"
    if 'acid' in c or 'regulator' in c: return "Acidity Regulators"
    if 'spice' in c or 'condiment' in c or 'seasoning' in c or 'herb' in c or 'chilli' in c: return "Spices & Herbs"
    if 'water' in c or 'liquid' in c: return "Liquids"
    if 'cocoa' in c or 'choco' in c: return "Cocoa Products"
    if 'nut' in c or 'cashew' in c or 'almond' in c: return "Nuts"
    
    return raw_category.title() # Fallback to original

def categorize_list_strictly(ingredients_list, df, model, embeddings):
    """
    Categorize ingredients with strict 1:1 voting AND normalization.
    Returns: (summary_df, debug_df)
    """
    categories = []
    debug_data = []
    
    # Ensure Category column exists
    if 'Category' not in df.columns:
        cat_col = next((c for c in df.columns if 'category' in c.lower()), None)
        if cat_col:
            df['Category'] = df[cat_col]
        else:
            return pd.DataFrame([['Uncategorized', len(ingredients_list)]], columns=['Category', 'Count']), pd.DataFrame()

    for ing_name in ingredients_list:
        raw_cat = "Uncategorized"
        
        # Get all potential matches info
        infos = find_info(ing_name, df, model, embeddings)
        
        # Pick the SINGLE BEST result
        if infos:
            best_info = infos[0]
            found = get_category_from_match(best_info, df)
            if found: raw_cat = found
        
        if raw_cat == "Uncategorized":
            raw_cat = heuristic_category_fallback(ing_name)
            
        # Normalize
        norm_cat = normalize_category(raw_cat)
        
        categories.append(norm_cat)
        debug_data.append({
            'Ingredient': ing_name, 
            'Raw Category': raw_cat, 
            'Normalized Category': norm_cat
        })
    
    # Use Counter for robust counting
    counts = Counter(categories)
    # Convert to DataFrame
    cat_df = pd.DataFrame(list(counts.items()), columns=['Category', 'Count'])
    debug_df = pd.DataFrame(debug_data)
    
    return cat_df, debug_df

# /-----------------------------------------------------\
# |         UPDATED INGREDIENT ANALYSIS FUNCTION        |
# \-----------------------------------------------------/
def find_info(query, df, model, ingredient_embeddings):
    """Function with smarter search logic."""
    if df.empty or ingredient_embeddings is None:
        return []

    query_norm = query.lower().strip()
    results = []

    # Stage 1: Regex
    ins_codes = re.findall(r'\b(\d{3,4}[a-z]?\(?[ivx]*\)?[a-z]?)\b', query_norm)
    if ins_codes:
        for ins_code in ins_codes:
            exact_match = df[df['INS Code'].str.contains(ins_code, na=False, regex=False)]
            if not exact_match.empty:
                row = exact_match.iloc[0]
                results.append({
                    "Ingredient": f"{query} (matched on: {ins_code})",
                    "Matched Ingredient": row["Ingredient Name"],
                    "Confidence": 100.0,
                    "Explanation": row["Explanation"],
                    "Uses": row["Uses"],
                    "Advantage": row["Advantage"],
                    "Disadvantage": row["Disadvantage"],
                })
            else:
                results.append({
                    "Ingredient": f"{query} (no match for: {ins_code})",
                    "Matched Ingredient": "Not Found in Dataset",
                    "Confidence": 0.0,
                    "Explanation": "-", "Uses": "-", "Advantage": "-", "Disadvantage": "-",
                })

    # Stage 2: Semantic Search
    found_positive_match = any(res["Confidence"] == 100.0 for res in results)
    if not found_positive_match:
        from sklearn.metrics.pairwise import cosine_similarity
        results = [] 
        query_emb = model.encode([query_norm], convert_to_tensor=True)
        sims = cosine_similarity(query_emb.cpu(), ingredient_embeddings.cpu())[0]
        best_idx = np.argmax(sims)
        best_score = sims[best_idx] * 100
        row = df.iloc[best_idx]
        results.append({
            "Ingredient": query,
            "Matched Ingredient": row["Ingredient Name"],
            "Confidence": round(float(best_score), 2),
            "Explanation": row["Explanation"],
            "Uses": row["Uses"],
            "Advantage": row["Advantage"],
            "Disadvantage": row["Disadvantage"],
        })
        
    return results

def search_knowledge_base(user_query: str, df, model, embeddings) -> str:
    """Search the ingredient knowledge base for relevant information.
    
    Encodes the user query, calculates similarity with ingredient embeddings,
    and returns formatted information if a match is found (score > 0.4).
    """
    try:
        from sklearn.metrics.pairwise import cosine_similarity
        query_norm = user_query.lower().strip()
        query_emb = model.encode([query_norm], convert_to_tensor=True)
        sims = cosine_similarity(query_emb.cpu(), embeddings.cpu())[0]
        best_idx = np.argmax(sims)
        best_score = float(sims[best_idx])
        
        if best_score > 0.4:
            row = df.iloc[best_idx]
            kb_info = f"""
**Knowledge Base Match** (confidence: {best_score*100:.1f}%):
- **Ingredient:** {row['Ingredient Name']}
- **Explanation:** {row['Explanation']}
- **Uses:** {row['Uses']}
- **Advantage:** {row['Advantage']}
- **Disadvantage:** {row['Disadvantage']}
"""
            return kb_info.strip()
    except Exception as e:
        return ""
    
    return ""

# ---------- Main Streamlit App Logic ----------

st.title("🌿 PackCheckAI")
st.markdown("""
<div style="background: linear-gradient(90deg, rgba(0, 230, 172, 0.1), rgba(76, 175, 80, 0.1)); padding: 20px; border-radius: 12px; border-left: 4px solid #00e6ac; margin: 20px 0;">
    <p style="font-size: 1.1em; color: #e0e0e0; margin: 0;">
        📸 <b>Smart Ingredient Analysis</b> - Upload an image of a food product's ingredient list and our AI will extract, identify, and analyze each component in detail. Ask questions about ingredients using our AI chatbot powered by Gemini.
    </p>
</div>
""", unsafe_allow_html=True)

# Load model and data globally (available for both OCR analysis and chatbot)
model = load_model()
df, ingredient_embeddings = load_data_and_embeddings(model)

# Create tabs for different sections
tab1, tab2 = st.tabs(["📋 Analyze Image", "💬 Ingredient Chatbot"])

with tab1:
    st.markdown("### Upload & Analyze")
    
    uploaded_file = st.file_uploader(
        "Choose an image of an ingredient list...", 
        type=["jpg", "jpeg", "png"],
        help="Upload a clear image of a product's ingredient list for analysis"
    )

    if uploaded_file is not None:
        # Convert uploaded file to an image
        image = Image.open(uploaded_file).convert('RGB')
        
        col1, col2 = st.columns(2)
        with col1:
            st.image(image, caption='Uploaded Image', width="stretch")

        with col2:
            # Create a unique ID for the file to prevent re-running extraction on every interaction
            file_id = f"{uploaded_file.name}_{uploaded_file.size}"
            
            if st.session_state.get('processed_file_id') != file_id:
                # --- NEW FILE DETECTED: RUN EXTRACTION ---
                with st.spinner('🔍 Reading and analyzing the image... Please wait.'):
                    logger.info("Processing uploaded image...")
                    # --- 1. OCR and Extraction Pipeline ---
                    img_rgb = np.array(image)
                    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
                    
                    preprocessed_img = preprocess_for_ocr(img_rgb)
                    lines = ocr_get_lines(preprocessed_img)
                    
                    structured_items = extract_sections_from_lines(lines)
                    region_items = region_based_extraction(img_bgr)
                    logger.info(f"OCR extracted {len(structured_items)} items from sections and {len(region_items)} from regions.")

                    raw_items, seen = [], set()
                    for item in structured_items + region_items:
                        norm = item.lower()
                        if norm not in seen:
                            raw_items.append(item)
                            seen.add(norm)

                    final_items = expand_nested_items(raw_items)
                    
                    clean_final, seen = [], set()
                    for it in final_items:
                        norm = it.lower()
                        if norm not in seen:
                            clean_final.append(it)
                            seen.add(norm)
                    
                    ocr_extracted_list = clean_ingredients(clean_final)

                    # --- 2. CHOOSE EXTRACTION METHOD (Hidden Logic) ---
                    if USE_GEMINI_EXTRACTION:
                        # 🔒 Use Gemini Vision AI (more accurate, hidden)
                        gemini_ingredients = extract_ingredients_with_gemini(image)
                        
                        if gemini_ingredients:  # If Gemini succeeded
                            final_ingredients_list = gemini_ingredients
                            logger.info(f"Gemini Extracted {len(gemini_ingredients)} ingredients.")
                        else:  # Fallback to OCR if Gemini fails
                            logger.warning("Gemini extraction returned empty. Falling back to OCR.")
                            final_ingredients_list = ocr_extracted_list
                    else:
                        # Use OCR method (for demonstration)
                        final_ingredients_list = ocr_extracted_list

                    # --- 3. Analysis Pipeline ---
                    analysis_results = []
                    for ingredient in final_ingredients_list:
                        infos = find_info(ingredient, df, model, ingredient_embeddings)
                        analysis_results.extend(infos)

                    # SAVE TO SESSION STATE
                    st.session_state['processed_file_id'] = file_id
                    st.session_state['active_analysis_results'] = analysis_results
                    st.session_state['active_ingredients_list'] = final_ingredients_list
                    st.session_state['extracted_ingredients'] = ", ".join(final_ingredients_list)
                    
                    # Save debug info
                    st.session_state['debug_info'] = {
                        'lines': lines,
                        'raw_items': raw_items,
                        'final_items': final_items,
                        'final_ingredients_list': final_ingredients_list
                    }
            else:
                # --- LOAD FROM CACHE ---
                analysis_results = st.session_state.get('active_analysis_results', [])
                final_ingredients_list = st.session_state.get('active_ingredients_list', [])
                
                # Load debug info for sidebar
                debug_info = st.session_state.get('debug_info', {})
                lines = debug_info.get('lines', [])
                raw_items = debug_info.get('raw_items', [])
                final_items = debug_info.get('final_items', [])
                final_ingredients_list = debug_info.get('final_ingredients_list', []) # Redundant but safe

        st.success("✅ Analysis Complete!")
        st.markdown("---")

        # --- 3. Display Results ---
        st.header("🔬 Final Ingredient Analysis")
        if not analysis_results:
            st.warning("Could not find any ingredients to analyze from the image.")
        else:
            # Start Grid Container
            st.markdown('<div class="ingredient-grid">', unsafe_allow_html=True)
            
            for info in analysis_results:
                if info["Matched Ingredient"] == "Not Found in Dataset":
                    st.markdown(f"""
                    <div class="ingredient-card-not-found-new">
                        <div class="ingredient-not-found-title">❌ {info['Ingredient']}</div>
                        <div class="ingredient-not-found-text">This ingredient could not be found in our database. Consider searching online for more information.</div>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    confidence = info['Confidence']
                    
                    # Skip ingredients with confidence below 40%
                    if confidence < 40:
                        continue
                    
                    # Determine badge color based on confidence
                    if confidence >= 80:
                        badge_class = "high"
                        badge_emoji = "✅"
                    elif confidence >= 50:
                        badge_class = "medium"
                        badge_emoji = "⚠️"
                    else:
                        badge_class = "low"
                        badge_emoji = "❓"
                    
                    # Using HTML <details> for the clickable dropdown
                    st.markdown(f"""
                    <details class="ingredient-tile-dropdown">
                        <summary class="tile-header">
                            <div class="tile-title-group">
                                <span class="confidence-badge {badge_class}">{badge_emoji} {confidence:.1f}%</span>
                                <div class="tile-name">{info['Ingredient']}</div>
                                <div class="tile-matched">Matched: {info['Matched Ingredient']}</div>
                            </div>
                        </summary>
                        <div class="tile-content">
                            <div class="tile-section">
                                <div class="tile-section-title">📖 Explanation</div>
                                <div class="tile-section-text">{info['Explanation']}</div>
                            </div>
                            <div class="tile-section">
                                <div class="tile-section-title">🍳 Uses & Applications</div>
                                <div class="tile-section-text">{info['Uses']}</div>
                            </div>
                            <div class="tile-section">
                                <div class="tile-section-title">✅ Advantages</div>
                                <div class="tile-section-text">{info['Advantage']}</div>
                            </div>
                            <div class="tile-section">
                                <div class="tile-section-title">⚠️ Disadvantages & Concerns</div>
                                <div class="tile-section-text">{info['Disadvantage']}</div>
                            </div>
                        </div>
                    </details>
                    """, unsafe_allow_html=True)
            
            # End Grid Container
            st.markdown('</div>', unsafe_allow_html=True)
        
        # --- 4. Ingredient Category Visualization (NEW) ---
        if final_ingredients_list:
            st.markdown("---")
            st.header("📊 Ingredient Category Analysis")
            
            # Categorize
            if not df.empty:
                # Use the detailed analysis results for better categorization
                # Use strict 1:1 voting + Normalization
                cat_counts, debug_df = categorize_list_strictly(final_ingredients_list, df, model, ingredient_embeddings)
                # cat_counts already has columns ['Category', 'Count'] from Counter logic
                
                # Custom Color Palette (Neon/Dark Theme Friendly)
                custom_colors = [
                    '#00ff88', '#00e6ac', '#2196F3', '#bb86fc', '#ff6b6b', 
                    '#f06292', '#ffb74d', '#4dd0e1', '#9575cd', '#a1887f'
                ]
                
                # Create cleaner, larger Pie Chart
                fig = px.pie(
                    cat_counts, 
                    values='Count', 
                    names='Category',
                    hole=0.5, # Donut chart
                    color_discrete_sequence=custom_colors
                )
                
                fig.update_traces(
                    textposition='outside', 
                    textinfo='label+percent',
                    hovertemplate='%{label}: <br>%{value} ingredients<br>(%{percent})',
                    pull=[0.05] * len(cat_counts), # Slight explosion effect for all
                    marker=dict(line=dict(color='#111820', width=3)),
                    textfont_size=14
                )
                
                fig.update_layout(
                    title=dict(
                        text='<b>Ingredient Categories</b>',
                        font=dict(size=24, color='#00ff88'),
                        y=0.95
                    ),
                    showlegend=True,
                    legend=dict(
                        orientation="h",
                        yanchor="bottom",
                        y=-0.2,
                        xanchor="center",
                        x=0.5,
                        font=dict(color="#e0e0e0")
                    ),
                    height=600, # Increased size
                    margin=dict(t=80, b=80, l=40, r=40),
                    paper_bgcolor='rgba(0,0,0,0)', # Transparent background
                    plot_bgcolor='rgba(0,0,0,0)'
                )
                
                st.plotly_chart(fig, width='stretch')
                
                with st.expander("📝 View Detailed Breakdown Table"):
                    st.dataframe(
                        cat_counts.style.background_gradient(cmap="Greens"), 
                        width='stretch'
                    )
                    
                with st.expander("🔍 Debug: See How We Categorized Each Item"):
                    if not debug_df.empty:
                        st.dataframe(debug_df, width='stretch')
                    else:
                        st.info("No debug data available.")
            else:
                st.warning("⚠️ Database not loaded. Cannot categorize ingredients.")

        st.markdown("---")

        # --- Debugging (Moved to Sidebar to reduce clutter) ---
        with st.sidebar:
            st.markdown("---")
            st.header("🛠️ Debugging")
            with st.expander("View Processing Details"):
                st.markdown("**1. Raw OCR Text**")
                st.code('\n'.join(lines), language='text')

                st.markdown("**2. Raw Extracted Items**")
                st.json(raw_items)
                
                st.markdown("**3. Expanded Items**")
                st.json(final_items)

                st.markdown("**4. Final Cleaned List**")
                st.json(final_ingredients_list)


# Move chat UI to tab2
with tab2:
    st.markdown("### 💬 Ingredient Chatbot")
    st.markdown("""
    <div style="background: rgba(0, 230, 172, 0.05); padding: 15px; border-radius: 8px; border-left: 3px solid #00e6ac; margin-bottom: 20px;">
        <small>💡 <b>Tip:</b> Upload an ingredient image in the "Analyze Image" tab first. The chatbot will automatically have access to the extracted ingredients and our ingredient database.</small>
    </div>
    """, unsafe_allow_html=True)
    
    if 'chat_messages' not in st.session_state:
        st.session_state['chat_messages'] = []

    # API Key Setup (Collapsible)
    with st.expander("⚙️ API Key Settings", expanded=False):

        st.markdown(f"**Active Model:** `{GEMINI_DEFAULT_MODEL}`")
        st.markdown("---")
        
        st.markdown("**Step 1: Paste your API Key**")
        key_input = st.text_input(
            "Gemini API key (session only)",
            type="password",
            placeholder="AIza... (starts with AIza)",
            help="Your API key is stored only in this browser session and never saved to disk."
        )
        
        st.markdown("**Step 2: Save or Clear**")
        col1, col2 = st.columns(2)
        with col1:
            if st.button("✅ Save API Key", width='stretch'):
                if key_input:
                    st.session_state['GEMINI_API_KEY'] = key_input
                    st.success("✅ Key Saved!")
                    st.rerun()
                else:
                    st.warning("⚠️ Please paste your API key first.")
        with col2:
            if st.button("🔄 Clear Key", width='stretch'):
                st.session_state['GEMINI_API_KEY'] = ""
                st.info("🔄 Session key cleared.")
                st.rerun()
        
        st.markdown("**Step 3: Status**")
        # Show API key status
        current_key = st.session_state.get('GEMINI_API_KEY', '')
        if current_key:
            st.success(f"✅ API Key Active • First 10 chars: `{current_key[:10]}...`")
        else:
            st.error("❌ No API key set. Please paste your Gemini API key above.")
    
    # Chat Display Area
    st.markdown("---")
    
    # Display chat history with styling
    chat_container = st.container()
    with chat_container:
        for msg in st.session_state['chat_messages']:
            with st.chat_message(msg['role']):
                st.markdown(msg['text'])
    
    # Input Area
    st.markdown("---")
    st.markdown("### Ask a Question")
    
    # Input Area (Fixed at bottom)
    if user_input := st.chat_input("Ask a question about the ingredients..."):
        logger.info(f"Chat Query: {user_input[:50]}...")
        
        # 1. Add User Message to History & Display
        st.session_state['chat_messages'].append({"role": "user", "text": user_input})
        with st.chat_message("user"):
            st.markdown(user_input)

        # 2. Generate & Display Assistant Response
        image_context = st.session_state.get('extracted_ingredients', '')
        
        with st.chat_message("assistant"):
            with st.spinner('🤔 Gemini is thinking...'):
                reply = get_chat_response(user_input, df, model, ingredient_embeddings, provider='gemini', context_text=image_context)
            st.markdown(reply)
            
        # 3. Add Assistant Message to History
        st.session_state['chat_messages'].append({"role": "assistant", "text": reply})
    
    st.markdown("---")
    st.caption("🔐 **Privacy:** Your API key is stored only in your browser session (not saved to disk). Chat history clears when you refresh the page.")
