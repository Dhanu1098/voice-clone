import os
import re
import uuid
import time
import types
import torch
import torchaudio
import numpy as np
from pathlib import Path
from chatterbox.mtl_tts import ChatterboxMultilingualTTS

PROJECT_ROOT = Path(__file__).resolve().parent.parent
UPLOADS_DIR = PROJECT_ROOT / "uploads"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
UPLOADS_DIR.mkdir(exist_ok=True)
OUTPUTS_DIR.mkdir(exist_ok=True)

MODEL_PATH = Path(
    os.environ.get(
        "CHATTERBOX_MODEL_PATH",
        r"C:\Users\Dhanu\.cache\huggingface\hub\models--ResembleAI--chatterbox\snapshots"
    )
)

if not MODEL_PATH.exists() or not any(MODEL_PATH.iterdir()):
    from huggingface_hub import snapshot_download
    _dir = snapshot_download(
        repo_id="ResembleAI/chatterbox",
        repo_type="model",
        allow_patterns=["ve.pt", "t3_mtl23ls_v2.safetensors", "s3gen.pt", "grapheme_mtl_merged_expanded_v1.json", "conds.pt", "Cangjie5_TC.json"],
    )
    MODEL_PATH = Path(_dir)
else:
    _snapshots = MODEL_PATH
    if _snapshots.name == "snapshots":
        _subdirs = [d for d in _snapshots.iterdir() if d.is_dir()]
        if _subdirs:
            MODEL_PATH = _subdirs[0]

ENGLISH_PRONUNCIATION = {
    "CEO": "सी ई ओ",
    "CTO": "सी टी ओ",
    "CFO": "सी एफ ओ",
    "COO": "सी ओ ओ",
    "AI": "ए आई",
    "ML": "एम एल",
    "IT": "आई टी",
    "API": "ए पी आई",
    "URL": "यू आर एल",
    "HTML": "एच टी एम एल",
    "CSS": "सी एस एस",
    "CEO": "सी ई ओ",
    "GPS": "जी पी एस",
    "USB": "यू एस बी",
    "WiFi": "वाई फाई",
    "Wi-Fi": "वाई फाई",
    "app": "एप",
    "App": "एप",
    "startup": "स्टार्टअप",
    "Startup": "स्टार्टअप",
    "funding": "फंडिंग",
    "Funding": "फंडिंग",
    "project": "प्रोजेक्ट",
    "Project": "प्रोजेक्ट",
    "company": "कंपनी",
    "Company": "कंपनी",
    "market": "मार्केट",
    "Market": "मार्केट",
    "business": "बिज़नेस",
    "Business": "बिज़नेस",
    "office": "ऑफिस",
    "Office": "ऑफिस",
    "manager": "मैनेजर",
    "Manager": "मैनेजर",
    "team": "टीम",
    "Team": "टीम",
    "meeting": "मीटिंग",
    "Meeting": "मीटिंग",
    "email": "ईमेल",
    "Email": "ईमेल",
    "phone": "फोन",
    "Phone": "फोन",
    "laptop": "लैपटॉप",
    "Laptop": "लैपटॉप",
    "computer": "कंप्यूटर",
    "Computer": "कंप्यूटर",
    "internet": "इंटरनेट",
    "Internet": "इंटरनेट",
    "software": "सॉफ्टवेयर",
    "Software": "सॉफ्टवेयर",
    "hardware": "हार्डवेयर",
    "Hardware": "हार्डवेयर",
    "digital": "डिजिटल",
    "Digital": "डिजिटल",
    "online": "ऑनलाइन",
    "Online": "ऑनलाइन",
    "bank": "बैंक",
    "Bank": "बैंक",
    "loan": "लोन",
    "Loan": "लोन",
    "insurance": "इंश्योरेंस",
    "Insurance": "इंश्योरेंस",
    "hospital": "हॉस्पिटल",
    "Hospital": "हॉस्पिटल",
    "doctor": "डॉक्टर",
    "Doctor": "डॉक्टर",
    "operation": "ऑपरेशन",
    "Operation": "ऑपरेशन",
    "test": "टेस्ट",
    "Test": "टेस्ट",
    "report": "रिपोर्ट",
    "Report": "रिपोर्ट",
    "college": "कॉलेज",
    "College": "कॉलेज",
    "school": "स्कूल",
    "School": "स्कूल",
    "university": "यूनिवर्सिटी",
    "University": "यूनिवर्सिटी",
    "exam": "एग्ज़ाम",
    "Exam": "एग्ज़ाम",
    "result": "रिजल्ट",
    "Result": "रिजल्ट",
    "pass": "पास",
    "Pass": "पास",
    "fail": "फेल",
    "Fail": "फेल",
    "job": "जॉब",
    "Job": "जॉब",
    "interview": "इंटरव्यू",
    "Interview": "इंटरव्यू",
    "salary": "सैलरी",
    "Salary": "सैलरी",
    "experience": "एक्सपीरियंस",
    "Experience": "एक्सपीरियंस",
    "professional": "प्रोफेशनल",
    "Professional": "प्रोफेशनल",
    "training": "ट्रेनिंग",
    "Training": "ट्रेनिंग",
    "career": "करियर",
    "Career": "करियर",
    "success": "सक्सेस",
    "Success": "सक्सेस",
    "future": "फ्यूचर",
    "Future": "फ्यूचर",
    "plan": "प्लान",
    "Plan": "प्लान",
    "target": "टारगेट",
    "Target": "टारगेट",
    "goal": "गोल",
    "Goal": "गोल",
    "mission": "मिशन",
    "Mission": "मिशन",
    "vision": "विज़न",
    "Vision": "विज़न",
    "power": "पावर",
    "Power": "पावर",
    "energy": "एनर्जी",
    "Energy": "एनर्जी",
    "machine": "मशीन",
    "Machine": "मशीन",
    "robot": "रोबोट",
    "Robot": "रोबोट",
    "system": "सिस्टम",
    "System": "सिस्टम",
    "data": "डेटा",
    "Data": "डेटा",
    "file": "फाइल",
    "File": "फाइल",
    "network": "नेटवर्क",
    "Network": "नेटवर्क",
    "server": "सर्वर",
    "Server": "सर्वर",
    "domain": "डोमेन",
    "Domain": "डोमेन",
    "website": "वेबसाइट",
    "Website": "वेबसाइट",
    "client": "क्लाइंट",
    "Client": "क्लाइंट",
    "customer": "कस्टमर",
    "Customer": "कस्टमर",
    "service": "सर्विस",
    "Service": "सर्विस",
    "support": "सपोर्ट",
    "Support": "सपोर्ट",
    "offer": "ऑफर",
    "Offer": "ऑफर",
    "discount": "डिस्काउंट",
    "Discount": "डिस्काउंट",
    "price": "प्राइस",
    "Price": "प्राइस",
    "budget": "बजट",
    "Budget": "बजट",
    "investment": "इन्वेस्टमेंट",
    "Investment": "इन्वेस्टमेंट",
    "profit": "प्रॉफिट",
    "Profit": "प्रॉफिट",
    "loss": "लॉस",
    "Loss": "लॉस",
    "share": "शेयर",
    "Share": "शेयर",
    "stock": "स्टॉक",
    "Stock": "स्टॉक",
    "expansion": "एक्सपेंशन",
    "Expansion": "एक्सपेंशन",
    "global": "ग्लोबल",
    "Global": "ग्लोबल",
    "international": "इंटरनेशनल",
    "International": "इंटरनेशनल",
    "national": "नेशनल",
    "National": "नेशनल",
    "social": "सोशल",
    "Social": "सोशल",
    "media": "मीडिया",
    "Media": "मीडिया",
    "platform": "प्लेटफॉर्म",
    "Platform": "प्लेटफॉर्म",
    "technology": "टेक्नोलॉजी",
    "Technology": "टेक्नोलॉजी",
    "science": "साइंस",
    "Science": "साइंस",
    "research": "रिसर्च",
    "Research": "रिसर्च",
    "innovation": "इनोवेशन",
    "Innovation": "इनोवेशन",
    "design": "डिज़ाइन",
    "Design": "डिज़ाइन",
    "brand": "ब्रांड",
    "Brand": "ब्रांड",
    "product": "प्रोडक्ट",
    "Product": "प्रोडक्ट",
    "marketing": "मार्केटिंग",
    "Marketing": "मार्केटिंग",
    "campaign": "कैंपेन",
    "Campaign": "कैंपेन",
    "strategy": "स्ट्रैटेजी",
    "Strategy": "स्ट्रैटेजी",
    "solution": "सलूशन",
    "Solution": "सलूशन",
    "performance": "परफॉर्मेंस",
    "Performance": "परफॉर्मेंस",
    "quality": "क्वालिटी",
    "Quality": "क्वालिटी",
    "standard": "स्टैंडर्ड",
    "Standard": "स्टैंडर्ड",
    "level": "लेवल",
    "Level": "लेवल",
    "speed": "स्पीड",
    "Speed": "स्पीड",
    "focus": "फोकस",
    "Focus": "फोकस",
    "program": "प्रोग्राम",
    "Program": "प्रोग्राम",
    "process": "प्रोसेस",
    "Process": "प्रोसेस",
    "management": "मैनेजमेंट",
    "Management": "मैनेजमेंट",
    "development": "डेवलपमेंट",
    "Development": "डेवलपमेंट",
    "industry": "इंडस्ट्री",
    "Industry": "इंडस्ट्री",
    "factory": "फैक्ट्री",
    "Factory": "फैक्ट्री",
    "construction": "कंस्ट्रक्शन",
    "Construction": "कंस्ट्रक्शन",
    "building": "बिल्डिंग",
    "Building": "बिल्डिंग",
    "station": "स्टेशन",
    "Station": "स्टेशन",
    "airport": "एयरपोर्ट",
    "Airport": "एयरपोर्ट",
    "ticket": "टिकट",
    "Ticket": "टिकट",
    "passport": "पासपोर्ट",
    "Passport": "पासपोर्ट",
    "visa": "वीज़ा",
    "Visa": "वीज़ा",
    "flight": "फ्लाइट",
    "Flight": "फ्लाइट",
    "hotel": "होटल",
    "Hotel": "होटल",
    "restaurant": "रेस्टोरेंट",
    "Restaurant": "रेस्टोरेंट",
    "menu": "मेन्यू",
    "Menu": "मेन्यू",
    "parking": "पार्किंग",
    "Parking": "पार्किंग",
    "traffic": "ट्रैफिक",
    "Traffic": "ट्रैफिक",
    "signal": "सिग्नल",
    "Signal": "सिग्नल",
    "sports": "स्पोर्ट्स",
    "Sports": "स्पोर्ट्स",
    "cricket": "क्रिकेट",
    "Cricket": "क्रिकेट",
    "football": "फुटबॉल",
    "Football": "फुटबॉल",
    "match": "मैच",
    "Match": "मैच",
    "score": "स्कोर",
    "Score": "स्कोर",
    "winner": "विनर",
    "Winner": "विनर",
    "trophy": "ट्रॉफी",
    "Trophy": "ट्रॉफी",
    "champion": "चैंपियन",
    "Champion": "चैंपियन",
    "tournament": "टूर्नामेंट",
    "Tournament": "टूर्नामेंट",
    "world cup": "वर्ल्ड कप",
    "World Cup": "वर्ल्ड कप",
    "Olympic": "ओलंपिक",
    "TV": "टीवी",
    "FM": "एफ एम",
    "OK": "ओके",
    "PDF": "पी डी एफ",
    "ID": "आई डी",
    "VIP": "वी आई पी",
    "SIM": "सिम",
    "ATM": "ए टी एम",
    "PIN": "पिन",
    "OTP": "ओ टी पी",
    "PAN": "पैन",
    "GST": "जी एस टी",
    "COVID": "कोविड",
    "PCR": "पी सी आर",
    "ICU": "आई सी यू",
    "OPD": "ओ पी डी",
    "EEG": "ई ई जी",
    "BBC": "बी बी सी",
    "CNN": "सी एन एन",
    "NASA": "नासा",
    "ISRO": "इसरो",
    "DRDO": "डी आर डी ओ",
    "IIT": "आई आई टी",
    "IIM": "आई आई एम",
    "MBA": "एम बी ए",
    "BBA": "बी बी ए",
    "BTech": "बी टेक",
    "MTech": "एम टेक",
    "PhD": "पी एच डी",
    "HTML": "एच टी एम एल",
    "CSS": "सी एस एस",
    "JavaScript": "जावास्क्रिप्ट",
    "Python": "पाइथन",
    "Google": "गूगल",
    "Microsoft": "माइक्रोसॉफ्ट",
    "Apple": "एपल",
    "Amazon": "अमेज़न",
    "Facebook": "फेसबुक",
    "Instagram": "इंस्टाग्राम",
    "WhatsApp": "व्हाट्सएप",
    "YouTube": "यूट्यूब",
    "Twitter": "ट्विटर",
    "Netflix": "नेटफ्लिक्स",
    "iPhone": "आईफोन",
    "Samsung": "सैमसंग",
    "Bangalore": "बैंगलोर",
    "Bengaluru": "बेंगलुरु",
    "Mumbai": "मुंबई",
    "Delhi": "दिल्ली",
    "Hyderabad": "हैदराबाद",
    "Pune": "पुणे",
    "Chennai": "चेन्नई",
    "Kolkata": "कोलकाता",
    "Jaipur": "जयपुर",
    "Lucknow": "लखनऊ",
    "India": "इंडिया",
    "America": "अमेरिका",
    "London": "लंदन",
    "Europe": "यूरोप",
    "Asia": "एशिया",
    "January": "जनवरी",
    "February": "फरवरी",
    "March": "मार्च",
    "April": "अप्रैल",
    "May": "मई",
    "June": "जून",
    "July": "जुलाई",
    "August": "अगस्त",
    "September": "सितंबर",
    "October": "अक्टूबर",
    "November": "नवंबर",
    "December": "दिसंबर",
}

HINGLISH_MAP = {
    "kaise": "कैसे", "ho": "हो", "hain": "हैं", "hai": "है", "tha": "था", "thi": "थी",
    "the": "थे", "hoga": "होगा", "hogi": "होगी", "honge": "होंगे",
    "nahi": "नहीं", "nhi": "नहीं", "nahin": "नहीं", "mat": "मत",
    "kyun": "क्यों", "kyu": "क्यों", "kya": "क्या", "kab": "कब", "kahan": "कहाँ",
    "kaha": "कहा", "kaun": "कौन", "kaisa": "कैसा", "kaisi": "कैसी",
    "mujhe": "मुझे", "mujhse": "मुझसे", "mujhko": "मुझको",
    "tumhe": "तुम्हें", "tumhara": "तुम्हारा", "tumhari": "तुम्हारी",
    "tumse": "तुमसे", "tum": "तुम", "tera": "तेरा", "teri": "तेरी",
    "apna": "अपना", "apni": "अपनी", "apne": "अपने",
    "mera": "मेरा", "meri": "मेरी", "mere": "मेरे",
    "humara": "हमारा", "humari": "हमारी", "hum": "हम",
    "uska": "उसका", "uski": "उसकी", "usne": "उसने",
    "unka": "उनका", "unki": "उनकी", "unhone": "उन्होंने",
    "unka": "उनका", "unko": "उनको",
    "ye": "ये", "yeh": "ये", "ya": "या", "yaad": "याद",
    "wo": "वो", "woh": "वो", "waha": "वहाँ", "wahan": "वहाँ",
    "yaha": "यहाँ", "yahan": "यहाँ", "idhar": "इधर", "udhar": "उधर",
    "abhi": "अभी", "baad": "बाद", "pehle": "पहले", "pahle": "पहले",
    "phir": "फिर", "fir": "फिर", "tab": "तब", "jab": "जब",
    "par": "पर", "lekin": "लेकिन", "aur": "और", "ya": "या",
    "toh": "तो", "to": "तो", "bhi": "भी", "hi": "ही",
    "se": "से", "ka": "का", "ki": "की", "ke": "के", "ko": "को",
    "me": "में", "mein": "में", "pe": "पे", "tak": "तक",
    "ke": "के", "wala": "वाला", "wali": "वाली", "wale": "वाले",
    "kar": "कर", "karo": "करो", "karna": "करना", "kare": "करे",
    "chalo": "चलो", "chal": "चल", "aa": "आ", "aao": "आओ",
    "ja": "जा", "jao": "जाओ", "jana": "जाना", "aa gaya": "आ गया",
    "bol": "बोल", "bolo": "बोलो", "dekho": "देखो", "suno": "सुनो",
    "khana": "खाना", "peena": "पीना", "sona": "सोना",
    "jaldi": "जल्दी", "dhire": "धीरे", "achhe": "अच्छे",
    "bahut": "बहुत", "thoda": "थोड़ा", "zyada": "ज़्यादा",
    "kam": "कम", "sab": "सब", "sabko": "सबको", "kuch": "कुछ",
    "koi": "कोई", "ek": "एक", "do": "दो", "char": "चार",
    "paanch": "पाँच", "che": "छह", "saat": "सात", "aath": "आठ",
    "das": "दस", "sau": "सौ", "hazar": "हज़ार", "lakh": "लाख", "crore": "करोड़",
    "accha": "अच्छा", "bahut": "बहुत", "bura": "बुरा", "sahi": "सही", "galat": "गलत",
    "pyara": "प्यारा", "pyari": "प्यारी", "sundar": "सुंदर",
    "chhota": "छोटा", "chhoti": "छोटी", "bada": "बड़ा", "badi": "बड़ी",
    "naya": "नया", "nayi": "नयी", "purana": "पुराना", "purani": "पुरानी",
    "ghar": "घर", "log": "लोग", "duniya": "दुनिया", "zindagi": "ज़िन्दगी",
    "mohabbat": "मोहब्बत", "dil": "दिल", "yaad": "याद", "sapna": "सपना",
    "subah": "सुबह", "shaam": "शाम", "raat": "रात", "din": "दिन",
    "aaj": "आज", "kal": "कल", "parso": "परसो", "tarso": "तरसो",
    "sukhi": "सुखी", "dukh": "दुख", "muskurahat": "मुस्कुराहट",
    "raja": "राजा", "rani": "रानी", "beta": "बेटा", "beti": "बेटी",
    "bhai": "भाई", "behen": "बहन", "pita": "पिता", "mata": "माता",
    "shukriya": "शुक्रिया", "dhanyavaad": "धन्यवाद", "namaste": "नमस्ते",
    "alvida": "अलविदा", "khuda": "ख़ुदा", "ram": "राम", "allah": "अल्लाह",
    "haan": "हाँ", "ji": "जी", "please": "कृपया", "sorry": "माफ़ करो",
    "ok": "ओके", "okay": "ओके",
    "chalo": "चलो", "chalte": "चलते", "ruk": "रुक", "ruko": "रुको",
    "baith": "बैठ", "baitho": "बैठो", "khade": "खड़े",
    "likhna": "लिखना", "padhna": "पढ़ना", "seekhna": "सीखना",
    "samjho": "समझो", "samjhe": "समझे", "samjhao": "समझाओ",
    "lao": "लाओ", "do": "दो", "lena": "लेना", "dena": "देना",
    "chalenge": "चलेंगे", "karenge": "करेंगे", "milenge": "मिलेंगे",
    "rahega": "रहेगा", "rahegi": "रहेगी",
    "sakta": "सकता", "sakti": "सकती", "sakte": "सकते",
    "raha": "रहा", "rahi": "रही", "rahe": "रहे",
    "gaya": "गया", "gayi": "गयी", "gaye": "गए",
    "aaya": "आया", "aayi": "आई", "aaye": "आए",
    "liya": "लिया", "liye": "लिए", "diya": "दिया", "diye": "दिए",
    "kaha": "कहा", "bola": "बोला", "bole": "बोले",
    "socha": "सोचा", "sochi": "सोची",
    "dekha": "देखा", "dekhi": "देखी", "sunna": "सुनना",
    "banana": "बनाना", "banana": "बनाना", "khelna": "खेलना",
    "music": "म्यूज़िक", "video": "वीडियो", "picture": "पिक्चर",
    "photo": "फोटो", "camera": "कैमरा", "picture": "पिक्चर",
    "movie": "मूवी", "film": "फिल्म", "song": "गाना",
    "bro": "भाई", "bhai": "भाई", "yaar": "यार", "dude": "दोस्त",
    "friend": "दोस्त", "dost": "दोस्त",
    "life": "लाइफ", "time": "टाइम", "year": "साल", "month": "महीना",
    "week": "हफ़्ता", "day": "दिन", "hour": "घंटा", "minute": "मिनट",
    "second": "सेकंड",
    "school": "स्कूल", "college": "कॉलेज", "office": "ऑफिस",
    "party": "पार्टी", "function": "फंक्शन",
    "price": "कीमत", "money": "पैसा", "bill": "बिल",
    "tax": "टैक्स", "free": "फ्री",
    "power": "पावर", "light": "लाइट", "switch": "स्विच",
    "charge": "चार्ज", "battery": "बैटरी",
    "mobile": "मोबाइल", "phone": "फोन", "screen": "स्क्रीन",
    "click": "क्लिक", "download": "डाउनलोड", "upload": "अपलोड",
    "share": "शेयर", "comment": "कमेंट", "like": "लाइक",
    "subscribe": "सब्सक्राइब", "follow": "फॉलो",
}

EMOTION_KEYWORDS = {
    "excited": [
        "वाह", "खुशी", "खुश", "जश्न", "हाँ!", "बधाई", "शानदार", "ज़बरदस्त",
        "शाबाश", "बहुत अच्छा", "कमाल", "अद्भुत", "बेहतरीन", "जीत", "जीता",
        "सपना सच", "कामयाब", "कामयाबी", "मुबारक", "चमत्कार", "इनाम",
        "येsss", "wow", "amazing", "bravo",
    ],
    "anger": [
        "गुस्सा", "नाराज़", "क्रोध", "बहस", "झगड़ा", "झगड़े", "लड़ाई",
        "अपमान", "धोखा", "फरेब", "जाल", "साज़िश", "बेईमान", "कत्ल",
        "हत्या", "अत्याचार", "ज़ुल्म", "अन्याय", "गाली", "लूट",
        "चोरी", "बलात्कार", "हमला",
    ],
    "sad": [
        "दुख", "दुःख", "रोना", "रोते", "रोया", "आँसू", "अकेला", "अकेली",
        "तकलीफ", "दर्द", "पीड़ा", "निराश", "हताश", "उदास", "उदासी",
        "विलाप", "शोक", "मौत", "गुज़र", "गए", "गुज़र गए", "बीमार",
        "असहाय", "तबाह", "टूट", "टूटी", "दर्दनाक", "अफसोस",
    ],
    "fear": [
        "डर", "भय", "खौफ", "घबरा", "डरावना", "भयानक", "खतरा", "खतरनाक",
        "संकट", "मुसीबत", "आपदा", "तूफान", "भूकंप", "बाढ़", "सुनामी",
        "हमला", "जान का खतरा", "मौत की सज़ा",
    ],
    "surprise": [
        "अरे!", "क्या!", "सच!", "अच्छा!", "ओ मेरे गॉड", "यकीन", "विश्वास",
        "हैरान", "अचंभा", "अवाक", "क्या बात", "गज़ब", "अनोखा",
        "निराला", "बेलीवेबल",
    ],
    "love": [
        "प्यार", "मोहब्बत", "इश्क़", "दिल", "दिलदार", "सुंदर", "खूबसूरत",
        "प्रेम", "प्रेमी", "प्रेमिका", "जान", "जानू", "प्यारे", "प्यारी",
        "आलिंगन", "गले", "चुंबन", "माशूक",
    ],
    "neutral": [],
}


def normalize_audio(audio: torch.Tensor, target_db: float = -20.0, peak_limit: float = 0.85) -> torch.Tensor:
    audio = audio.float()
    rms = torch.sqrt(torch.mean(audio ** 2))
    target_rms = 10 ** (target_db / 20)
    if rms > 0:
        gain = target_rms / rms
        audio = audio * gain
    audio = torch.clamp(audio, -peak_limit, peak_limit)
    return audio


def trim_tts_output(
    audio: torch.Tensor,
    sample_rate: int,
    frame_ms: int = 20,
    silence_threshold_db: float = -40.0,
    max_internal_silence_ms: int = 1000,
    fade_ms: int = 30,
) -> torch.Tensor:
    audio_np = audio.squeeze().cpu().numpy().astype(np.float32)
    frame_len = int(sample_rate * frame_ms / 1000)
    if frame_len == 0 or len(audio_np) < frame_len:
        return audio
    n_frames = len(audio_np) // frame_len
    threshold_linear = 10 ** (silence_threshold_db / 20)
    rms = np.array([np.sqrt(np.mean(audio_np[i * frame_len:(i + 1) * frame_len] ** 2)) for i in range(n_frames)])
    is_speech = rms >= threshold_linear
    first_speech = 0
    for i, s in enumerate(is_speech):
        if s:
            first_speech = max(0, i - 1)
            break
    max_silence_frames = int(max_internal_silence_ms / frame_ms)
    consecutive_silence = 0
    cut_frame = n_frames
    for i in range(first_speech, n_frames):
        if is_speech[i]:
            consecutive_silence = 0
        else:
            consecutive_silence += 1
            if consecutive_silence >= max_silence_frames:
                cut_frame = i - consecutive_silence + 1
                break
    end_frame = cut_frame
    while end_frame > first_speech and not is_speech[end_frame - 1]:
        end_frame -= 1
    end_frame = min(end_frame + int(200 / frame_ms), cut_frame)
    start_sample = first_speech * frame_len
    end_sample = min(end_frame * frame_len, len(audio_np))
    trimmed = audio_np[start_sample:end_sample].copy()
    fade_samples = int(sample_rate * fade_ms / 1000)
    if fade_samples > 0 and len(trimmed) > fade_samples:
        fade = np.cos(np.linspace(0, np.pi / 2, fade_samples)) ** 2
        trimmed[-fade_samples:] *= fade
    return torch.from_numpy(trimmed).unsqueeze(0).float()


def crossfade_concat(chunks: list, sample_rate: int, crossfade_ms: int = 50) -> torch.Tensor:
    if not chunks:
        return torch.zeros(1, 1)
    if len(chunks) == 1:
        return chunks[0]
    cf_samples = int(sample_rate * crossfade_ms / 1000)
    result = chunks[0].clone()
    for chunk in chunks[1:]:
        if chunk.shape[-1] == 0:
            continue
        overlap = min(cf_samples, result.shape[-1], chunk.shape[-1])
        if overlap > 0:
            fade_out = torch.linspace(1.0, 0.0, overlap, dtype=torch.float32)
            fade_in = torch.linspace(0.0, 1.0, overlap, dtype=torch.float32)
            result[:, -overlap:] = result[:, -overlap:] * fade_out + chunk[:, :overlap] * fade_in
            result = torch.cat([result, chunk[:, overlap:]], dim=1)
        else:
            result = torch.cat([result, chunk], dim=1)
    return result


def preprocess_reference_audio(audio_path: str, sample_rate: int = 24000, peak_target: float = 0.95) -> str:
    import tempfile
    wav, sr = torchaudio.load(audio_path)
    if sr != sample_rate:
        wav = torchaudio.functional.resample(wav, sr, sample_rate)
    wav = wav.float()
    wav = wav - wav.mean()
    peak = wav.abs().max()
    if peak > peak_target and peak > 0:
        wav = wav * (peak_target / peak)
    tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    torchaudio.save(tmp.name, wav, sample_rate)
    tmp.close()
    return tmp.name


def patch_chatterbox_f32(model) -> None:
    try:
        _tokzr = model.s3gen.tokenizer
        _orig_log_mel = _tokzr.log_mel_spectrogram.__func__
        def _f32_log_mel(self_tokzr, audio, padding=0):
            if torch.is_tensor(audio):
                audio = audio.float()
            return _orig_log_mel(self_tokzr, audio, padding)
        _tokzr.log_mel_spectrogram = types.MethodType(_f32_log_mel, _tokzr)
    except Exception:
        pass
    try:
        _ve = model.ve
        _orig_ve_forward = _ve.forward.__func__
        def _f32_ve_forward(self_ve, mels):
            return _orig_ve_forward(self_ve, mels.float())
        _ve.forward = types.MethodType(_f32_ve_forward, _ve)
    except Exception:
        pass


EFFECT_PRESETS = {
    "none": {
        "name": "None",
        "description": "No effects - clean output",
        "effects_chain": [],
    },
    "cinematic": {
        "name": "Cinematic",
        "description": "Warm cinematic voice for movie explanations",
        "effects_chain": [
            {"type": "reverb", "enabled": True, "params": {"room_size": 0.65, "damping": 0.27, "wet_level": 0.01, "dry_level": 0.13, "width": 0.92}},
            {"type": "delay", "enabled": True, "params": {"delay_seconds": 0.10, "feedback": 0.15, "mix": 0.00}},
            {"type": "compressor", "enabled": True, "params": {"threshold_db": -25.5, "ratio": 4.0, "attack_ms": 10.0, "release_ms": 100.0}},
            {"type": "highpass", "enabled": True, "params": {"cutoff_frequency_hz": 105.0}},
        ],
    },
    "radio": {
        "name": "Radio",
        "description": "Thin AM-radio voice with compression",
        "effects_chain": [
            {"type": "highpass", "enabled": True, "params": {"cutoff_frequency_hz": 300.0}},
            {"type": "lowpass", "enabled": True, "params": {"cutoff_frequency_hz": 3500.0}},
            {"type": "compressor", "enabled": True, "params": {"threshold_db": -15.0, "ratio": 6.0, "attack_ms": 5.0, "release_ms": 50.0}},
            {"type": "gain", "enabled": True, "params": {"gain_db": 6.0}},
        ],
    },
    "echo_chamber": {
        "name": "Echo Chamber",
        "description": "Spacious reverb with trailing echo",
        "effects_chain": [
            {"type": "reverb", "enabled": True, "params": {"room_size": 0.85, "damping": 0.3, "wet_level": 0.45, "dry_level": 0.55, "width": 1.0}},
            {"type": "delay", "enabled": True, "params": {"delay_seconds": 0.25, "feedback": 0.3, "mix": 0.2}},
        ],
    },
    "deep_voice": {
        "name": "Deep Voice",
        "description": "Lower pitch with added warmth",
        "effects_chain": [
            {"type": "pitch_shift", "enabled": True, "params": {"semitones": -3.0}},
            {"type": "lowpass", "enabled": True, "params": {"cutoff_frequency_hz": 6000.0}},
            {"type": "compressor", "enabled": True, "params": {"threshold_db": -18.0, "ratio": 3.0, "attack_ms": 10.0, "release_ms": 150.0}},
        ],
    },
    "robotic": {
        "name": "Robotic",
        "description": "Metallic robotic voice",
        "effects_chain": [
            {"type": "chorus", "enabled": True, "params": {"rate_hz": 0.2, "depth": 1.0, "feedback": 0.35, "centre_delay_ms": 7.0, "mix": 0.5}},
        ],
    },
}


def apply_effects(audio: torch.Tensor, sample_rate: int, effects_chain: list) -> torch.Tensor:
    if not effects_chain:
        return audio
    try:
        from pedalboard import Pedalboard, Reverb, Delay, Compressor, HighpassFilter, LowpassFilter, Gain, Chorus, PitchShift
    except ImportError:
        print("[TTS] pedalboard not installed, skipping effects. Run: pip install pedalboard")
        return audio

    effect_map = {
        "reverb": Reverb,
        "delay": Delay,
        "compressor": Compressor,
        "highpass": HighpassFilter,
        "lowpass": LowpassFilter,
        "gain": Gain,
        "chorus": Chorus,
        "pitch_shift": PitchShift,
    }

    plugins = []
    for effect in effects_chain:
        if not effect.get("enabled", True):
            continue
        effect_type = effect.get("type")
        cls = effect_map.get(effect_type)
        if cls is None:
            continue
        params = effect.get("params", {})
        try:
            plugins.append(cls(**params))
        except Exception as e:
            print(f"[TTS] Warning: could not create {effect_type}: {e}")

    if not plugins:
        return audio

    board = Pedalboard(plugins)
    audio_np = audio.squeeze().cpu().numpy().astype(np.float32)
    if audio_np.ndim == 1:
        audio_np = audio_np[np.newaxis, :]
    processed = board(audio_np, sample_rate)
    if processed.shape[0] == 1:
        processed = processed[0]
    return torch.from_numpy(processed).unsqueeze(0).float()


class TTSEngine:
    def __init__(self):
        self.model = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self._ref_cache = {}
        print(f"[TTS] Device: {self.device}")
        if self.device == "cuda":
            print(f"[TTS] GPU: {torch.cuda.get_device_name(0)}")
            print(f"[TTS] VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

    def load_model(self):
        if self.model is not None:
            return
        print("[TTS] Loading Chatterbox Multilingual model...")
        t0 = time.time()
        self.model = ChatterboxMultilingualTTS.from_local(str(MODEL_PATH), device=self.device)
        patch_chatterbox_f32(self.model)
        print(f"[TTS] Model loaded in {time.time() - t0:.1f}s")
        if self.device == "cuda":
            used = torch.cuda.memory_allocated(0) / 1024**3
            print(f"[TTS] VRAM used: {used:.2f} GB")

    @staticmethod
    def _chunk_text_hindi(text: str, max_chars: int = 200) -> list[str]:
        sentences = re.split(r'(?<=[।!?])\s*', text)
        sub_sentences = []
        for s in sentences:
            s = s.strip()
            if not s:
                continue
            parts = re.split(r'(?<=[\.,])\s*', s)
            for p in parts:
                p = p.strip()
                if p:
                    sub_sentences.append(p)
        chunks = []
        current = ""
        for s in sub_sentences:
            if len(current) + len(s) + 1 > max_chars:
                if current:
                    chunks.append(current.strip())
                if len(s) > max_chars:
                    words = s.split()
                    for w in words:
                        if len(current) + len(w) + 1 > max_chars:
                            if current:
                                chunks.append(current.strip())
                            current = w
                        else:
                            current = (current + " " + w).strip()
                else:
                    current = s
            else:
                current = (current + " " + s).strip()
        if current.strip():
            chunks.append(current.strip())
        if not chunks and text.strip():
            chunks = [text.strip()]
        return chunks

    @staticmethod
    def _number_to_hindi(n: int) -> str:
        u = {
            0:'', 1:'एक', 2:'दो', 3:'तीन', 4:'चार', 5:'पाँच', 6:'छह',
            7:'सात', 8:'आठ', 9:'नौ', 10:'दस', 11:'ग्यारह', 12:'बारह',
            13:'तेरह', 14:'चौदह', 15:'पंद्रह', 16:'सोलह', 17:'सत्रह',
            18:'अठारह', 19:'उन्नीस', 20:'बीस', 21:'इक्कीस', 22:'बाईस',
            23:'तेईस', 24:'चौबीस', 25:'पच्चीस', 26:'छब्बीस', 27:'सत्ताईस',
            28:'अट्ठाईस', 29:'उनतीस', 30:'तीस', 31:'इकतीस', 32:'बत्तीस',
            33:'तैंतीस', 34:'चौंतीस', 35:'पैंतीस', 36:'छत्तीस', 37:'सैंतीस',
            38:'अड़तीस', 39:'उनतालीस', 40:'चालीस', 50:'पचास', 60:'साठ',
            70:'सत्तर', 80:'अस्सी', 90:'नब्बे', 100:'सौ',
        }
        if n in u:
            return u[n]
        if n < 100:
            t = (n // 10) * 10
            o = n % 10
            base = u.get(t, '')
            return (base + ' ' + u.get(o, '')).strip() if o else base
        if n < 1000:
            h = n // 100
            r = n % 100
            s = u.get(h, '') + ' सौ'
            return s if r == 0 else s + ' ' + TTSEngine._number_to_hindi(r)
        if n < 100000:
            t = n // 1000
            r = n % 1000
            s = TTSEngine._number_to_hindi(t) + ' हज़ार'
            return s if r == 0 else s + ' ' + TTSEngine._number_to_hindi(r)
        if n < 10000000:
            l = n // 100000
            r = n % 100000
            s = TTSEngine._number_to_hindi(l) + ' लाख'
            return s if r == 0 else s + ' ' + TTSEngine._number_to_hindi(r)
        if n < 1000000000:
            c = n // 10000000
            r = n % 10000000
            s = TTSEngine._number_to_hindi(c) + ' करोड़'
            return s if r == 0 else s + ' ' + TTSEngine._number_to_hindi(r)
        return str(n)

    @staticmethod
    def _number_to_english(n: int) -> str:
        ones = ['', 'one', 'two', 'three', 'four', 'five', 'six', 'seven',
                'eight', 'nine', 'ten', 'eleven', 'twelve', 'thirteen', 'fourteen',
                'fifteen', 'sixteen', 'seventeen', 'eighteen', 'nineteen']
        tens = ['', '', 'twenty', 'thirty', 'forty', 'fifty',
                'sixty', 'seventy', 'eighty', 'ninety']
        if n < 20:
            return ones[n]
        if n < 100:
            return tens[n // 10] + ('' if n % 10 == 0 else ' ' + ones[n % 10])
        if n < 1000:
            return ones[n // 100] + ' hundred' + ('' if n % 100 == 0 else ' ' + TTSEngine._number_to_english(n % 100))
        if n < 1000000:
            return TTSEngine._number_to_english(n // 1000) + ' thousand' + ('' if n % 1000 == 0 else ' ' + TTSEngine._number_to_english(n % 1000))
        return str(n)

    @staticmethod
    def _year_to_english(n: int) -> str:
        if n >= 2000 and n < 2010:
            return 'two thousand' + ('' if n == 2000 else ' ' + TTSEngine._number_to_english(n % 1000))
        if n >= 1000 and n <= 9999:
            first = n // 100
            second = n % 100
            part1 = TTSEngine._number_to_english(first)
            part2 = TTSEngine._number_to_english(second) if second > 0 else ''
            return (part1 + ' ' + part2).strip()
        return TTSEngine._number_to_english(n)

    @staticmethod
    def _number_to_ordinal(n: int) -> str:
        ordinal_ones = {
            0: 'zeroth', 1: 'first', 2: 'second', 3: 'third', 4: 'fourth',
            5: 'fifth', 6: 'sixth', 7: 'seventh', 8: 'eighth', 9: 'ninth',
            10: 'tenth', 11: 'eleventh', 12: 'twelfth', 13: 'thirteenth',
            14: 'fourteenth', 15: 'fifteenth', 16: 'sixteenth', 17: 'seventeenth',
            18: 'eighteenth', 19: 'nineteenth',
        }
        ordinal_tens = {
            20: 'twentieth', 30: 'thirtieth', 40: 'fortieth', 50: 'fiftieth',
            60: 'sixtieth', 70: 'seventieth', 80: 'eightieth', 90: 'ninetieth',
        }
        if n in ordinal_ones:
            return ordinal_ones[n]
        if n in ordinal_tens:
            return ordinal_tens[n]
        if n < 100:
            t = (n // 10) * 10
            o = n % 10
            return TTSEngine._number_to_english(t) + ' ' + ordinal_ones.get(o, str(o))
        return TTSEngine._number_to_english(n)

    @staticmethod
    def _is_hindi_context(token: str) -> bool:
        return bool(re.search(r'[\u0900-\u097F]', token))

    def _normalize_numbers(self, text: str) -> str:
        tokens = text.split()
        result = []
        total = len(tokens)

        for i, token in enumerate(tokens):
            m = re.match(r'^(\d+)([.,;:!?।\)]*)$', token)
            if not m:
                m = re.match(r'^(\d+\.\d+)([.,;:!?।\)]*)$', token)
            if not m:
                result.append(token)
                continue

            num_str = m.group(1)
            punct = m.group(2)

            try:
                num = int(num_str)
            except ValueError:
                result.append(token)
                continue

            prev_tok = tokens[i - 1] if i > 0 else ''
            next_tok = tokens[i + 1] if i < total - 1 else ''

            prev_hindi = self._is_hindi_context(prev_tok)
            next_hindi = self._is_hindi_context(next_tok)

            ENGLISH_MONTHS = {
                'January', 'February', 'March', 'April', 'May', 'June',
                'July', 'August', 'September', 'October', 'November', 'December',
            }
            next_clean = re.sub(r'[.,;:!?।]+$', '', next_tok)
            is_date = next_clean in ENGLISH_MONTHS

            prev_clean = re.sub(r'[.,;:!?।]+$', '', prev_tok)
            prev_is_month = prev_clean in ENGLISH_MONTHS

            is_year = (len(num_str) == 4 and 1900 <= num <= 2099)

            if is_date:
                word = self._number_to_english(num)
            elif prev_is_month:
                word = self._number_to_english(num)
            elif is_year:
                word = self._year_to_english(num)
            elif prev_hindi or next_hindi:
                word = self._number_to_hindi(num)
            else:
                word = self._number_to_english(num)

            result.append(word + punct)

        return ' '.join(result)

    @staticmethod
    def _replace_english_words(text: str) -> str:
        words = text.split()
        result = []
        for word in words:
            clean = re.sub(r'[.,;:!?।]+$', '', word)
            punct = word[len(clean):]
            if clean in ENGLISH_PRONUNCIATION:
                result.append(ENGLISH_PRONUNCIATION[clean] + punct)
            else:
                result.append(word)
        return " ".join(result)

    @staticmethod
    def _detect_emotion(text: str) -> str:
        text_lower = text.lower()
        scores = {}
        for emotion, keywords in EMOTION_KEYWORDS.items():
            if emotion == "neutral":
                continue
            score = 0
            for kw in keywords:
                count = text_lower.count(kw.lower())
                score += count
            scores[emotion] = score

        exclamations = text.count('!')
        if exclamations > 0:
            scores["excited"] = scores.get("excited", 0) + exclamations * 2

        questions = text.count('?') + text.count('क्या') + text.count('कैसे') + text.count('क्यों')
        if questions > 2:
            scores["surprise"] = scores.get("surprise", 0) + questions

        ellipsis = text.count('...')
        if ellipsis > 0:
            scores["sad"] = scores.get("sad", 0) + ellipsis

        if not scores or max(scores.values()) == 0:
            return "neutral"

        best = max(scores, key=scores.get)
        return best

    @staticmethod
    def _emotion_to_params(emotion: str, base_exaggeration: float, base_cfg: float, base_temp: float) -> tuple:
        overrides = {
            "excited":   (0.80, 0.30, 0.85),
            "anger":     (0.85, 0.25, 0.90),
            "sad":       (0.25, 0.50, 0.65),
            "fear":      (0.70, 0.35, 0.80),
            "surprise":  (0.75, 0.30, 0.85),
            "love":      (0.55, 0.45, 0.75),
            "neutral":   (None, None, None),
        }
        exag, cfg, temp = overrides.get(emotion, (None, None, None))
        if exag is None:
            return base_exaggeration, base_cfg, base_temp
        exag = base_exaggeration * 0.3 + exag * 0.7
        cfg = base_cfg * 0.3 + cfg * 0.7
        temp = base_temp * 0.3 + temp * 0.7
        return round(exag, 3), round(cfg, 3), round(temp, 3)

    @staticmethod
    def _clean_noise(text: str) -> str:
        text = re.sub(r'https?://\S+', '', text)
        text = re.sub(r'www\.\S+', '', text)
        text = re.sub(r'\S+@\S+\.\S+', '', text)
        text = re.sub(r'#\S+', '', text)
        text = re.sub(r'@\w+', '', text)
        return text.strip()

    @staticmethod
    def _fix_elongation(text: str) -> str:
        text = re.sub(r'(\w)\1{2,}', r'\1', text)
        text = re.sub(r'([\u0900-\u097F])\1{2,}', r'\1', text)
        return text

    @staticmethod
    def _remove_fillers(text: str) -> str:
        FILLERS = [
            r'\bum+\b', r'\buh+\b', r'\bhmm+\b', r'\bhmm\b',
            r'\bah+\b', r'\ber+\b', r'\blike\b',
            r'\bमम\b', r'\bह्म्म+\b',
        ]
        for pat in FILLERS:
            text = re.sub(pat, '', text, flags=re.IGNORECASE)
        return re.sub(r'\s{2,}', ' ', text).strip()

    @staticmethod
    def _expand_abbreviations(text: str) -> str:
        ABBREVS = {
            "Dr.": "डॉक्टर", "Dr": "डॉक्टर",
            "Mr.": "मिस्टर", "Mr": "मिस्टर",
            "Mrs.": "मिसेज़", "Mrs": "मिसेज़",
            "Ms.": "मिज़", "Ms": "मिज़",
            "Prof.": "प्रोफेसर", "Prof": "प्रोफेसर",
            "Rs.": "रुपये", "Rs": "रुपये",
            "No.": "नंबर", "No": "नंबर",
            "vs": "बनाम", "vs.": "बनाम",
            "etc.": "इत्यादि", "etc": "इत्यादि",
            "approx.": "लगभग", "approx": "लगभग",
            "max.": "अधिकतम", "max": "अधिकतम",
            "min.": "न्यूनतम", "min": "न्यूनतम",
            "temp.": "तापमान", "temp": "तापमान",
            "dept.": "विभाग", "dept": "विभाग",
            "govt.": "सरकार", "govt": "सरकार",
            "Gen.": "जनरल", "Gen": "जनरल",
            "Col.": "कर्नल", "Col": "कर्नल",
            "Maj.": "मेजर", "Maj": "मेजर",
            "Capt.": "कैप्टन", "Capt": "कैप्टन",
            "Pres.": "राष्ट्रपति", "Pres": "राष्ट्रपति",
            "CM": "मुख्यमंत्री",
            "MP": "सांसद",
            "MLA": "विधायक",
            "CEO": "सी ई ओ",
            "CFO": "सी एफ ओ",
            "CTO": "सी टी ओ",
        }
        words = text.split()
        result = []
        for word in words:
            clean = re.sub(r'[,;:!?।)]+$', '', word)
            punct = word[len(clean):]
            if clean in ABBREVS:
                result.append(ABBREVS[clean] + punct)
            else:
                result.append(word)
        return " ".join(result)

    @staticmethod
    def _normalize_currency(text: str) -> str:
        def _replace_currency(match):
            symbol = match.group(1)
            num_str = match.group(2)
            try:
                num = float(num_str)
                is_int = '.' not in num_str
            except ValueError:
                return match.group(0)
            if is_int:
                num = int(num)

            if symbol in ('₹', '₨') or symbol.lower() in ('rs', 'inr'):
                prefix = "रुपये"
            elif symbol == '$':
                prefix = "डॉलर"
            elif symbol == '€':
                prefix = "यूरो"
            elif symbol == '£':
                prefix = "पाउंड"
            else:
                return match.group(0)

            if is_int:
                return prefix + " " + TTSEngine._number_to_hindi(int(num))
            return prefix + " " + TTSEngine._number_to_hindi(int(num)) + " और " + TTSEngine._number_to_hindi(int(round((num - int(num)) * 100))) + " पैसे"

        text = re.sub(r'([₹$€£])\s*(\d+(?:\.\d+)?)', _replace_currency, text)
        text = re.sub(r'\b(Rs|rs|INR|inr)\.?\s*(\d+(?:\.\d+)?)', _replace_currency, text)
        return text

    @staticmethod
    def _normalize_percentage(text: str) -> str:
        def _replace_pct(match):
            num_str = match.group(1)
            try:
                num = float(num_str)
                is_int = '.' not in num_str
            except ValueError:
                return match.group(0)
            if is_int:
                return TTSEngine._number_to_hindi(int(num)) + " प्रतिशत"
            whole = int(num)
            decimal = int(round((num - whole) * 10))
            if decimal == 0:
                return TTSEngine._number_to_hindi(whole) + " प्रतिशत"
            return TTSEngine._number_to_hindi(whole) + " दशमलव " + TTSEngine._number_to_hindi(decimal) + " प्रतिशत"

        text = re.sub(r'(\d+(?:\.\d+)?)\s*%', _replace_pct, text)

        FRACTIONS = {'½': 'आधा', '⅓': 'एक तिहाई', '⅔': 'दो तिहाई', '¼': 'चौथाई', '¾': 'तीन चौथाई'}
        for sym, word in FRACTIONS.items():
            text = text.replace(sym, word)
        return text

    @staticmethod
    def _normalize_phone(text: str) -> str:
        def _phone_to_words(match):
            digits = re.sub(r'\D', '', match.group(0))
            if len(digits) < 10 or len(digits) > 13:
                return match.group(0)
            DIGIT_WORDS = {
                '0': 'शून्य', '1': 'एक', '2': 'दो', '3': 'तीन', '4': 'चार',
                '5': 'पाँच', '6': 'छह', '7': 'सात', '8': 'आठ', '9': 'नौ',
            }
            return ' '.join(DIGIT_WORDS.get(d, d) for d in digits)

        text = re.sub(r'(?<!\w)(\+?\d[\d\s\-]{8,14}\d)(?!\w)', _phone_to_words, text)
        return text

    @staticmethod
    def _normalize_time_date(text: str) -> str:
        def _replace_time(match):
            h = int(match.group(1))
            m = int(match.group(2)) if match.group(2) else 0
            h_word = TTSEngine._number_to_english(h)
            if m == 0:
                return h_word + " बजे"
            if m == 15:
                return "सवा " + h_word + " बजे"
            if m == 30:
                return "साढ़े " + h_word + " बजे"
            if m == 45:
                next_h = h + 1 if h < 12 else 1
                return "पौने " + TTSEngine._number_to_english(next_h) + " बजे"
            return h_word + " बजके " + TTSEngine._number_to_english(m) + " मिनट"

        text = re.sub(r'\b(\d{1,2})(?::(\d{2}))?\s*(?:am|AM)\b', lambda m: _replace_time(m) + " सुबह", text)
        text = re.sub(r'\b(\d{1,2})(?::(\d{2}))?\s*(?:pm|PM)\b', lambda m: _replace_time(m) + " शाम", text)
        text = re.sub(r'(?<![:\d])(\d{1,2}):(\d{2})(?!\d)', _replace_time, text)

        def _replace_slash_date(match):
            d = int(match.group(1))
            m = int(match.group(2))
            y = int(match.group(3))
            HINDI_MONTHS = {
                1: 'जनवरी', 2: 'फरवरी', 3: 'मार्च', 4: 'अप्रैल', 5: 'मई', 6: 'जून',
                7: 'जुलाई', 8: 'अगस्त', 9: 'सितंबर', 10: 'अक्टूबर', 11: 'नवंबर', 12: 'दिसंबर',
            }
            month_name = HINDI_MONTHS.get(m, str(m))
            return TTSEngine._number_to_ordinal(d) + " " + month_name + " " + TTSEngine._number_to_english(y)

        text = re.sub(r'\b(\d{1,2})/(\d{1,2})/(\d{4})\b', _replace_slash_date, text)
        text = re.sub(r'\b(\d{1,2})-(\d{1,2})-(\d{4})\b', _replace_slash_date, text)

        return text

    @staticmethod
    def _hinglish_to_devanagari(text: str) -> str:
        tokens = text.split()
        result = []
        for token in tokens:
            clean = re.sub(r'[,;:!?।.)]+$', '', token)
            punct = token[len(clean):]
            if clean in HINGLISH_MAP:
                result.append(HINGLISH_MAP[clean] + punct)
            elif re.match(r'^[a-zA-Z]+$', clean) and not clean.istitle() and len(clean) > 2:
                lower = clean.lower()
                if lower in HINGLISH_MAP:
                    result.append(HINGLISH_MAP[lower] + punct)
                else:
                    result.append(token)
            else:
                result.append(token)
        return " ".join(result)

    @staticmethod
    def _insert_pauses(text: str) -> str:
        text = re.sub(r'\s*,\s*', '। ', text)
        text = re.sub(r'\s*;\s*', '। ', text)
        text = re.sub(r'\.{3}', '।', text)
        return text

    def _preprocess_text(self, text: str) -> str:
        text = self._clean_noise(text)
        text = self._fix_elongation(text)
        text = self._remove_fillers(text)
        text = self._normalize_time_date(text)
        text = self._expand_abbreviations(text)
        text = self._normalize_currency(text)
        text = self._normalize_percentage(text)
        text = self._normalize_phone(text)
        text = self._hinglish_to_devanagari(text)
        text = self._replace_english_words(text)
        text = self._normalize_numbers(text)
        return text

    def generate( 
        self, 
        text: str, 
        reference_audio: str, 
        language_id: str = "hi", 
        exaggeration: float = 0.5, 
        cfg_weight: float = 0.5, 
        temperature: float = 0.8, 
        auto_emotion: bool = False,
        seed: int = 42,
        effects_chain: list = None,
    ) -> str: 
        self.load_model() 

        if seed is not None:
            torch.manual_seed(seed)
            if self.device == "cuda" and torch.cuda.is_available():
                torch.cuda.manual_seed(seed)

        ref_audio = preprocess_reference_audio(reference_audio, sample_rate=self.model.sr if self.model else 24000)

        text = self._preprocess_text(text) 
        chunks = self._chunk_text_hindi(text, max_chars=200) 
        
        print(f"[TTS] Generating {len(chunks)} chunk(s)...") 
        
        all_wav = [] 
        total_t0 = time.time() 
        
        for i, chunk_text in enumerate(chunks): 
            chunk_seed = (seed + i) if seed is not None else None
            min_expected_dur = max(1.0, len(chunk_text) / 50.0)
            
            for attempt in range(3):
                if chunk_seed is not None:
                    torch.manual_seed(chunk_seed)
                    if self.device == "cuda" and torch.cuda.is_available():
                        torch.cuda.manual_seed(chunk_seed)

                print(f"[TTS] Chunk {i+1}/{len(chunks)}{' (retry '+str(attempt)+')' if attempt else ''}: {chunk_text[:60]}...") 
                
                t0 = time.time() 
                wav = self.model.generate( 
                    text=chunk_text, 
                    language_id=language_id, 
                    audio_prompt_path=ref_audio, 
                    exaggeration=exaggeration, 
                    cfg_weight=cfg_weight, 
                    temperature=temperature,
                    repetition_penalty=2.0,
                ) 
                wav = trim_tts_output(wav, self.model.sr)
                wav = normalize_audio(wav)
                chunk_dur = wav.shape[-1] / self.model.sr
                print(f"[TTS] Chunk {i+1} done in {time.time()-t0:.1f}s ({chunk_dur:.1f}s audio, expected ~{min_expected_dur:.1f}s)") 
                
                if chunk_dur >= min_expected_dur * 0.6 or attempt == 2:
                    all_wav.append(wav.cpu())
                    break
                else:
                    print(f"[TTS] Chunk {i+1} too short ({chunk_dur:.1f}s < {min_expected_dur:.1f}s), retrying...")
                    chunk_seed = (seed + i + attempt * 1000) if seed is not None else None
            
        try:
            os.unlink(ref_audio)
        except Exception:
            pass

        return self._save_audio(all_wav, total_t0, effects_chain=effects_chain)

    def _save_audio(self, all_wav: list, total_t0: float, effects_chain: list = None) -> str:
        if len(all_wav) == 1:
            final_wav = all_wav[0]
        else:
            final_wav = crossfade_concat(all_wav, self.model.sr, crossfade_ms=50)

        if effects_chain:
            print(f"[TTS] Applying {len(effects_chain)} effect(s)...")
            final_wav = apply_effects(final_wav, self.model.sr, effects_chain)

        out_name = f"{uuid.uuid4().hex[:8]}.wav"
        out_path = str(OUTPUTS_DIR / out_name)
        torchaudio.save(out_path, final_wav, self.model.sr)
        total_dur = final_wav.shape[-1] / self.model.sr
        print(f"[TTS] Total: {time.time()-total_t0:.1f}s for {total_dur:.1f}s audio -> {out_name}")
        del final_wav
        del all_wav
        if self.device == "cuda":
            torch.cuda.empty_cache()
        return out_name


engine = TTSEngine()
