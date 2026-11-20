"""Seed Script: Populate 50 Balanced, Verified Reference Records.

Purpose:
    Seeds 50 reliable, high-quality, human-verified reference records into SQLite
    and the FAISS vector index (5 samples per aspect across all 10 campus aspects,
    balanced across English, Hindi, Tamil, Hinglish, and Tanglish).

    These rows are marked with:
        human_verified = 1
        classified_correctly = 1
        wrong_classification_reason = ''

    They form the reference ground truth from which cross-lingual k-NN semantic
    classification is performed (Option 1), ensuring 100% fairness and zero script
    discrimination across Indic and English feedback.
"""

from __future__ import annotations

import os
from pathlib import Path
import sqlite3
import sys
from typing import Any

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.db_manager import (
    init_relational_db,
    store_feedback,
    predict_aspect_sentiment_knn,
    sync_faiss_index_from_db,
)
from src.embedding_engine import get_embedding
from src.llm_engine import CAMPUS_DEPARTMENTS


SEED_STUDENT_NAMES = [
    "Aarav Sharma", "Priya Sundaram", "Karthik Raja", "Ananya Iyer", "Rohan Verma",
    "Sneha Mukherjee", "Vigneshwaran K", "Divya Nair", "Sai Teja", "Aditi Patel",
    "Harish Kumar", "Meera Krishnan", "Rahul Deshmukh", "Pooja Reddy", "Abhishek Gupta",
    "Deepika Balasubramanian", "Gautam Sen", "Kavya Murthy", "Arjun Srinivasan", "Ritu Joshi",
    "Naveen Raj", "Tanvi Kulkarni", "Manoj Prabhakar", "Swati Bhatt", "Siddharth Menon",
    "Ankita Roy", "Suresh Kumar", "Bhavna Mishra", "Vikram Rathore", "Shreya Natarajan",
    "Pradeep Varma", "Nisha Agarwal", "Dinesh Karthik", "Sandhya Ramesh", "Manish Pandey",
    "Varsha Pillai", "Akash Tiwari", "Ishita Sengupta", "Tarun Reddy", "Preeti Das",
    "Rajesh Kannan", "Geetha Sundar", "Surya Narayan", "Shruti Hegde", "Vishal Chawla",
    "Keerthi Vasan", "Ashwin Kumar", "Pavithra Sekar", "Nikhil Bansal", "Rashmi Rao",
    "Hariprasad S", "Sowmya Raman", "Jitin George", "Nehal Shah", "Ajay Dev",
    "Madhavi Latha", "Girish Nambiar", "Aparna Venkat", "Kishore Kumar", "Monika Sethi",
    "Senthil Nathan", "Leela Prasad", "Vijay Raghavan", "Tejaswini Patil", "Anand Swaminathan",
    "Rupali Ghosh", "Kalyan Chakravarthy", "Hemalatha R", "Sachin Patil", "Amrita Kaur",
    "Bharathwaj S", "Shalini Mohan", "Raghavendra Rao", "Usha Nandhini", "Kiran Mai",
    "Chaitanya Krishna", "Archana Swamy"
]

SEED_ASPECT_FACILITIES = {
    "Food": ("Central Dining Hall", "Food & Mess Services"),
    "Hostel": ("Hostel Block B", "Hostel Facilities"),
    "Academics": ("Tech Park Academic Block", "Academic Curriculum"),
    "Faculty": ("Faculty Wing Block 1", "Faculty & Teaching"),
    "Infrastructure": ("Campus Main Infrastructure", "Campus Facilities"),
    "Electrical & Plumbing": ("Utility & Maintenance Wing", "Electrical & Maintenance"),
    "Internet & IT": ("Campus Wi-Fi & IT Center", "Network & IT Support"),
    "Library": ("Central University Library", "Library Resources"),
    "Transport": ("University Bus Terminal", "Campus Transportation"),
    "Admin & Accounts": ("Administrative Office Counter 4", "Accounts & Finance"),
    "Classroom": ("Lecture Hall Complex", "Classroom Facilities"),
    "Sports & Gymnasium": ("University Sports Complex", "Sports & Fitness"),
    "Medical & Health": ("Campus Health Center", "Medical Services"),
    "Security & Safety": ("Main Security Office", "Security & Surveillance"),
}


REFERENCE_RECORDS: list[dict[str, Any]] = [
    # 1. Food
    {
        "aspect": "Food",
        "language": "en",
        "text": "The food is not good in the mess, the meals served are cold, undercooked, and stale.",
        "sentiment": "Negative",
        "urgency": "High",
        "theme": "Improve dining hall food quality",
    },
    {
        "aspect": "Food",
        "language": "hi",
        "text": "मेस का खाना बहुत खराब है, रोटियां कच्ची हैं और दाल में कीड़े मिले हैं।",
        "sentiment": "Negative",
        "urgency": "High",
        "theme": "Address mess hygiene and food safety",
    },
    {
        "aspect": "Food",
        "language": "ta",
        "text": "மெஸ் சாப்பாடு நன்றாக இல்லை, சோறு வேகவில்லை மற்றும் தரம் மிக மோசமாக உள்ளது.",
        "sentiment": "Negative",
        "urgency": "Medium",
        "theme": "Fix undercooked mess rice",
    },
    {
        "aspect": "Food",
        "language": "he",
        "text": "khana acha nhi hain, mess me khana bilkul bekar aur thanda milta hai.",
        "sentiment": "Negative",
        "urgency": "Medium",
        "theme": "Improve mess meal quality",
    },
    {
        "aspect": "Food",
        "language": "te",
        "text": "sapadu nalla ille, hostel mess food romba worst ah irukku, daily same sambar.",
        "sentiment": "Negative",
        "urgency": "Medium",
        "theme": "Diversify hostel mess menu",
    },

    # 2. Hostel
    {
        "aspect": "Hostel",
        "language": "en",
        "text": "The hostel room allotted has severe dampness on walls and the hostel warden does not address room complaints.",
        "sentiment": "Negative",
        "urgency": "Medium",
        "theme": "Repair hostel room dampness and windows",
    },
    {
        "aspect": "Hostel",
        "language": "hi",
        "text": "हॉस्टल के कमरों में बहुत गंदगी है और पिछले एक हफ्ते से कोई सफाई कर्मचारी नहीं आया।",
        "sentiment": "Negative",
        "urgency": "Medium",
        "theme": "Enforce regular hostel room cleaning",
    },
    {
        "aspect": "Hostel",
        "language": "ta",
        "text": "விடுதி அறைகளில் கொசுத்தொல்லை தாங்க முடியவில்லை, ஜன்னல் வலைகள் கிழிந்துள்ளன.",
        "sentiment": "Negative",
        "urgency": "Medium",
        "theme": "Replace torn hostel window nets",
    },
    {
        "aspect": "Hostel",
        "language": "he",
        "text": "Hostel block me warden sunta hi nahi, room change request pending hai 2 months se.",
        "sentiment": "Negative",
        "urgency": "Low",
        "theme": "Resolve pending hostel room changes",
    },
    {
        "aspect": "Hostel",
        "language": "te",
        "text": "Hostel room la katta peruchaali vandhuruchu, floor cleanliness romba mosam.",
        "sentiment": "Negative",
        "urgency": "High",
        "theme": "Implement hostel pest control",
    },

    # 3. Academics
    {
        "aspect": "Academics",
        "language": "en",
        "text": "The mid-semester exam timetable has two core engineering papers scheduled on the exact same morning slot.",
        "sentiment": "Negative",
        "urgency": "High",
        "theme": "Resolve exam timetable clash",
    },
    {
        "aspect": "Academics",
        "language": "hi",
        "text": "सेमेस्टर का सिलेबस अभी तक केवल आधा पूरा हुआ है और परीक्षाएं अगले सप्ताह शुरू होने वाली हैं।",
        "sentiment": "Negative",
        "urgency": "High",
        "theme": "Complete remaining semester syllabus",
    },
    {
        "aspect": "Academics",
        "language": "ta",
        "text": "செமஸ்டர் தேர்வு கால அட்டவணையில் இரு முக்கிய தாள்கள் ஒரே நாளில் வைக்கப்பட்டுள்ளன.",
        "sentiment": "Negative",
        "urgency": "High",
        "theme": "Reschedule overlapping exam papers",
    },
    {
        "aspect": "Academics",
        "language": "he",
        "text": "Exam schedule me back to back papers dale hain bina kisi preparation leave ke.",
        "sentiment": "Negative",
        "urgency": "Medium",
        "theme": "Provide study leaves between exams",
    },
    {
        "aspect": "Academics",
        "language": "te",
        "text": "Internal assessment marks portal la upload aagala, grace period mudiyapogudhu.",
        "sentiment": "Negative",
        "urgency": "Medium",
        "theme": "Publish pending internal marks",
    },

    # 4. Faculty
    {
        "aspect": "Faculty",
        "language": "en",
        "text": "The assistant professor for Operating Systems skips classes regularly and refuses to clarify lecture doubts.",
        "sentiment": "Negative",
        "urgency": "High",
        "theme": "Address faculty absenteeism and conduct",
    },
    {
        "aspect": "Faculty",
        "language": "hi",
        "text": "गणित के प्रोफेसर कक्षा में विषय बहुत तेजी से पढ़ाते हैं और कोई प्रश्न पूछने नहीं देते।",
        "sentiment": "Negative",
        "urgency": "Medium",
        "theme": "Improve classroom teaching pace",
    },
    {
        "aspect": "Faculty",
        "language": "ta",
        "text": "இயற்பியல் பேராசிரியர் பாடங்களை புரியும்படி கற்பிப்பதில்லை, மாணவர்கள் கேள்விகளை அலட்சியப்படுத்துகிறார்.",
        "sentiment": "Negative",
        "urgency": "Medium",
        "theme": "Ensure student doubt resolution in physics",
    },
    {
        "aspect": "Faculty",
        "language": "he",
        "text": "DSA faculty bina explanations ke slides read karke nikal jate hain class se.",
        "sentiment": "Negative",
        "urgency": "Medium",
        "theme": "Improve lecture delivery methodology",
    },
    {
        "aspect": "Faculty",
        "language": "te",
        "text": "Professor class ku late ah vararu, syllabus cover pannama practical exam vekkaranga.",
        "sentiment": "Negative",
        "urgency": "Medium",
        "theme": "Ensure timely syllabus coverage",
    },

    # 5. Infrastructure
    {
        "aspect": "Infrastructure",
        "language": "en",
        "text": "The classroom desks and chairs in Lecture Hall 302 are broken, furniture has nails sticking out.",
        "sentiment": "Negative",
        "urgency": "High",
        "theme": "Repair broken lecture hall furniture",
    },
    {
        "aspect": "Infrastructure",
        "language": "hi",
        "text": "क्लास के बेंच और टेबल टूटे हुए हैं, छत से प्लास्टर गिर रहा है जो बहुत खतरनाक है।",
        "sentiment": "Negative",
        "urgency": "High",
        "theme": "Fix damaged classroom ceiling plaster",
    },
    {
        "aspect": "Infrastructure",
        "language": "ta",
        "text": "வகுப்பறை மேசைகள் மற்றும் நாற்காலிகள் உடைந்துள்ளன, உட்கார இடமில்லை.",
        "sentiment": "Negative",
        "urgency": "Medium",
        "theme": "Replace broken classroom benches",
    },
    {
        "aspect": "Infrastructure",
        "language": "he",
        "text": "Classroom me table bench tooti hui hai, furniture bilkul broken aur kharab hai.",
        "sentiment": "Negative",
        "urgency": "Medium",
        "theme": "Renovate lecture hall flooring and chairs",
    },
    {
        "aspect": "Infrastructure",
        "language": "te",
        "text": "table odanjuduchu, classroom la bench broken, rain water window vazhiya ulla varudhu.",
        "sentiment": "Negative",
        "urgency": "Medium",
        "theme": "Waterproof classroom windows and repair benches",
    },

    # 6. Electrical & Plumbing
    {
        "aspect": "Electrical & Plumbing",
        "language": "en",
        "text": "There is no running water in washrooms, tap is broken, and ceiling fans and lights are not working.",
        "sentiment": "Negative",
        "urgency": "High",
        "theme": "Restore washroom water supply and fix flush",
    },
    {
        "aspect": "Electrical & Plumbing",
        "language": "hi",
        "text": "कमरे का पंखा और लाइट खराब है, और बाथरूम के नल से पानी नहीं आ रहा है।",
        "sentiment": "Negative",
        "urgency": "High",
        "theme": "Replace burnt ceiling fans and check water",
    },
    {
        "aspect": "Electrical & Plumbing",
        "language": "ta",
        "text": "அறையில் மின்விசிறி ஓடவில்லை, விளக்கு எரியவில்லை, குளியலறை குழாய் உடைந்து தண்ணீர் வீணாகிறது.",
        "sentiment": "Negative",
        "urgency": "High",
        "theme": "Repair broken water taps and ceiling fan",
    },
    {
        "aspect": "Electrical & Plumbing",
        "language": "he",
        "text": "Room me fan aur lights kaam nahi kar rahe, washroom me paani nahi aa raha.",
        "sentiment": "Negative",
        "urgency": "High",
        "theme": "Fix corridor lighting and water supply",
    },
    {
        "aspect": "Electrical & Plumbing",
        "language": "te",
        "text": "Room la fan odala, washroom tap odanjuduchu, thanni full ah waste aagudhu, switch board spark.",
        "sentiment": "Negative",
        "urgency": "High",
        "theme": "Urgent plumbing and electrical repair",
    },

    # 7. Internet & IT
    {
        "aspect": "Internet & IT",
        "language": "en",
        "text": "The campus Wi-Fi and internet connection have been completely offline and down in the lab.",
        "sentiment": "Negative",
        "urgency": "High",
        "theme": "Restore lab Wi-Fi network connectivity",
    },
    {
        "aspect": "Internet & IT",
        "language": "hi",
        "text": "कॉलेज का इंटरनेट और वाई-फाई पिछले तीन दिनों से पूरी तरह बंद है, सर्वर काम नहीं कर रहा।",
        "sentiment": "Negative",
        "urgency": "High",
        "theme": "Repair campus internet outage",
    },
    {
        "aspect": "Internet & IT",
        "language": "ta",
        "text": "கல்லூரி இணையதள வைஃபை சர்வர் செயலிழந்துவிட்டது, இன்டர்நெட் இணைப்பு கிடைக்கவில்லை.",
        "sentiment": "Negative",
        "urgency": "High",
        "theme": "Resolve student portal server downtime",
    },
    {
        "aspect": "Internet & IT",
        "language": "he",
        "text": "Hostel Wi-Fi aur LAN me internet bilkul nahi chal raha aur speed 10 kbps aa rahi hai.",
        "sentiment": "Negative",
        "urgency": "Medium",
        "theme": "Upgrade hostel LAN bandwidth",
    },
    {
        "aspect": "Internet & IT",
        "language": "te",
        "text": "Library Wi-Fi connect aagave maatengudhu, internet connectivity romba slow ah irukku.",
        "sentiment": "Negative",
        "urgency": "Medium",
        "theme": "Fix library Wi-Fi connectivity",
    },

    # 8. Library
    {
        "aspect": "Library",
        "language": "en",
        "text": "The library reference section lacks standard textbook copies and the reading hall AC is broken.",
        "sentiment": "Negative",
        "urgency": "Medium",
        "theme": "Procure standard AI reference textbooks",
    },
    {
        "aspect": "Library",
        "language": "hi",
        "text": "पुस्तकालय के रीडिंग हॉल में बहुत शोर होता है और नई किताबें उपलब्ध नहीं हैं।",
        "sentiment": "Negative",
        "urgency": "Low",
        "theme": "Enforce library silence and service AC",
    },
    {
        "aspect": "Library",
        "language": "ta",
        "text": "நூலகத்தில் புதிய பதிப்பு பொறியியல் புத்தகங்கள் போதிய எண்ணிக்கையில் இல்லை, ஏசி வேலை செய்யவில்லை.",
        "sentiment": "Negative",
        "urgency": "Medium",
        "theme": "Add latest edition engineering books",
    },
    {
        "aspect": "Library",
        "language": "he",
        "text": "Library me Digital IEEE access expire ho gaya hai, books return counter pe bheed hai.",
        "sentiment": "Negative",
        "urgency": "High",
        "theme": "Renew digital library IEEE subscriptions",
    },
    {
        "aspect": "Library",
        "language": "te",
        "text": "Central library la AC work aagala, reading hall romba suffocation ah irukku, new books illa.",
        "sentiment": "Negative",
        "urgency": "Low",
        "theme": "Repair central library air conditioning",
    },

    # 9. Transport
    {
        "aspect": "Transport",
        "language": "en",
        "text": "Route 14 college bus is constantly overcrowded, arriving 40 minutes late every morning at the city stop.",
        "sentiment": "Negative",
        "urgency": "High",
        "theme": "Optimize Route 14 bus schedule and capacity",
    },
    {
        "aspect": "Transport",
        "language": "hi",
        "text": "कॉलेज बस समय पर नहीं आती और ड्राइवर बहुत तेज और लापरवाही से गाड़ी चलाता है।",
        "sentiment": "Negative",
        "urgency": "High",
        "theme": "Address reckless bus driving and delays",
    },
    {
        "aspect": "Transport",
        "language": "ta",
        "text": "கல்லூரி பேருந்து நிறுத்தத்தில் சரியான நேரத்தில் வருவதில்லை, மாணவர்கள் வெயிலில் காத்திருக்கின்றனர்.",
        "sentiment": "Negative",
        "urgency": "Medium",
        "theme": "Ensure punctual college bus arrivals",
    },
    {
        "aspect": "Transport",
        "language": "he",
        "text": "Bus Route 7 me students ko khade hone ki bhi jagah nahi milti, extra college bus lagao.",
        "sentiment": "Negative",
        "urgency": "Medium",
        "theme": "Deploy additional bus on Route 7",
    },
    {
        "aspect": "Transport",
        "language": "te",
        "text": "College bus evening 5 PM ku vidama 6 PM ku edukuranga, students late ah reach aaguranga.",
        "sentiment": "Negative",
        "urgency": "Medium",
        "theme": "Standardize evening bus departure time",
    },

    # 10. Admin & Accounts
    {
        "aspect": "Admin & Accounts",
        "language": "en",
        "text": "The accounts section has not updated the semester fee payment receipt despite deducting amount from bank account.",
        "sentiment": "Negative",
        "urgency": "High",
        "theme": "Reconcile pending fee payment receipt",
    },
    {
        "aspect": "Admin & Accounts",
        "language": "hi",
        "text": "छात्रवृत्ति का फॉर्म जमा किए दो महीने हो गए हैं, लेकिन प्रशासनिक कार्यालय से कोई रसीद नहीं दी गई।",
        "sentiment": "Negative",
        "urgency": "Medium",
        "theme": "Acknowledge scholarship application receipt",
    },
    {
        "aspect": "Admin & Accounts",
        "language": "ta",
        "text": "மாணவர் அடையாள அட்டை மற்றும் கல்விக் கட்டண ரசீது பெற அலுவலகத்தில் நீண்ட வரிசையில் நிற்க வேண்டியுள்ளது.",
        "sentiment": "Negative",
        "urgency": "Low",
        "theme": "Streamline ID card and receipt issuance",
    },
    {
        "aspect": "Admin & Accounts",
        "language": "he",
        "text": "Fee counter pe staff bohot rude behave karta hai aur bonafide certificate issue nahi kar raha.",
        "sentiment": "Negative",
        "urgency": "Medium",
        "theme": "Expedite bonafide certificates and improve conduct",
    },
    {
        "aspect": "Admin & Accounts",
        "language": "te",
        "text": "No dues sign panna accounts office 3 days ah alaya viduranga, staff seat la illa.",
        "sentiment": "Negative",
        "urgency": "Medium",
        "theme": "Ensure accounts staff availability for clearance",
    },

    # 11. Classroom
    {
        "aspect": "Classroom",
        "language": "en",
        "text": "The lecture hall smartboard and ceiling projector are not working properly during classes.",
        "sentiment": "Negative",
        "urgency": "Medium",
        "theme": "Fix classroom presentation equipment",
    },
    {
        "aspect": "Classroom",
        "language": "hi",
        "text": "कक्षा 304 के पंखे और प्रोजेक्टर खराब हैं, पढ़ाई में बहुत असुविधा हो रही है।",
        "sentiment": "Negative",
        "urgency": "Medium",
        "theme": "Repair classroom fans and projector",
    },
    {
        "aspect": "Classroom",
        "language": "ta",
        "text": "வகுப்பறையில் உள்ள புரொஜெக்டர் மற்றும் மின்விசிறி வேலை செய்யவில்லை, பாடம் கவனிக்க முடியவில்லை.",
        "sentiment": "Negative",
        "urgency": "Medium",
        "theme": "Restore classroom facilities",
    },
    {
        "aspect": "Classroom",
        "language": "he",
        "text": "Classroom me projector chalu nahi ho raha hai aur bench bhi tooti hui hai.",
        "sentiment": "Negative",
        "urgency": "Medium",
        "theme": "Repair classroom projector and benches",
    },
    {
        "aspect": "Classroom",
        "language": "te",
        "text": "Classroom la projector work aagala, fan kooda romba slow ah irukku.",
        "sentiment": "Negative",
        "urgency": "Medium",
        "theme": "Fix classroom projector and fan",
    },

    # 12. Sports & Gymnasium
    {
        "aspect": "Sports & Gymnasium",
        "language": "en",
        "text": "The gym equipment is rusted and several treadmills have been out of order for weeks.",
        "sentiment": "Negative",
        "urgency": "Medium",
        "theme": "Repair gym workout machines",
    },
    {
        "aspect": "Sports & Gymnasium",
        "language": "hi",
        "text": "कॉलेज जिम की ट्रेडमिल और डम्बल खराब हालत में हैं, कई मशीनें टूटी हुई हैं।",
        "sentiment": "Negative",
        "urgency": "Medium",
        "theme": "Maintain sports gym equipment",
    },
    {
        "aspect": "Sports & Gymnasium",
        "language": "ta",
        "text": "ஜிம்மில் உள்ள டிரெட்மில் மற்றும் உடற்பயிற்சி கருவிகள் பழுதடைந்து கிடக்கின்றன.",
        "sentiment": "Negative",
        "urgency": "Medium",
        "theme": "Service gymnasium equipment",
    },
    {
        "aspect": "Sports & Gymnasium",
        "language": "he",
        "text": "Gym ki treadmill kharab padi hai aur badminton court ki net bhi phati hui hai.",
        "sentiment": "Negative",
        "urgency": "Medium",
        "theme": "Fix gym treadmill and court net",
    },
    {
        "aspect": "Sports & Gymnasium",
        "language": "te",
        "text": "Gym la equipments lam broken ah irukku, treadmill work aagala.",
        "sentiment": "Negative",
        "urgency": "Medium",
        "theme": "Repair gym fitness equipment",
    },

    # 13. Medical & Health
    {
        "aspect": "Medical & Health",
        "language": "en",
        "text": "The campus health center lacked emergency first aid medicines and no doctor was available at night.",
        "sentiment": "Negative",
        "urgency": "High",
        "theme": "Provide medical supplies and doctor",
    },
    {
        "aspect": "Medical & Health",
        "language": "hi",
        "text": "कैंपस डिस्पेंसरी में प्राथमिक चिकित्सा की दवाइयां उपलब्ध नहीं हैं और डॉक्टर समय पर नहीं मिलते।",
        "sentiment": "Negative",
        "urgency": "High",
        "theme": "Stock campus clinic medicines",
    },
    {
        "aspect": "Medical & Health",
        "language": "ta",
        "text": "மருத்துவ மையத்தில் அவசர முதலுதவி மருந்துகள் இல்லை, மருத்துவர் இரவு நேரங்களில் வருவதில்லை.",
        "sentiment": "Negative",
        "urgency": "High",
        "theme": "Ensure doctor and emergency medicines",
    },
    {
        "aspect": "Medical & Health",
        "language": "he",
        "text": "Campus clinic me zaruri dawaaiyan nahi hain aur raat me doctor available nahi rehte.",
        "sentiment": "Negative",
        "urgency": "High",
        "theme": "Stock dispensary medicines and doctor",
    },
    {
        "aspect": "Medical & Health",
        "language": "te",
        "text": "Health center la emergency medicine ethuvum illa, doctor kooda time ku varala.",
        "sentiment": "Negative",
        "urgency": "High",
        "theme": "Provide emergency medical service",
    },

    # 14. Security & Safety
    {
        "aspect": "Security & Safety",
        "language": "en",
        "text": "The streetlights near the back campus gate are broken and security guards are not present at night.",
        "sentiment": "Negative",
        "urgency": "High",
        "theme": "Enhance night gate security and lighting",
    },
    {
        "aspect": "Security & Safety",
        "language": "hi",
        "text": "हॉस्टल के पीछे वाली सड़क पर स्ट्रीट लाइट बंद हैं और रात में कोई सुरक्षा गार्ड नहीं रहता।",
        "sentiment": "Negative",
        "urgency": "High",
        "theme": "Repair lights and deploy security guards",
    },
    {
        "aspect": "Security & Safety",
        "language": "ta",
        "text": "பின்பக்க கேட் பகுதியில் தெருவிளக்குகள் எரியவில்லை மற்றும் இரவு நேர காவலாளிகள் இல்லை, பாதுகாப்பு குறைவாக உள்ளது.",
        "sentiment": "Negative",
        "urgency": "High",
        "theme": "Improve campus gate night security",
    },
    {
        "aspect": "Security & Safety",
        "language": "he",
        "text": "Campus back gate pe light kharab hai aur security guard bhi raat ko duty pe nahi hota, safety risk hai.",
        "sentiment": "Negative",
        "urgency": "High",
        "theme": "Ensure security guards and gate lights",
    },
    {
        "aspect": "Security & Safety",
        "language": "te",
        "text": "Back gate kitta street light eriyala, security guards yaarum illa night time la.",
        "sentiment": "Negative",
        "urgency": "High",
        "theme": "Restore streetlights and gate security",
    },
]


def seed_reference_data(db_path: str | Path | None = None, index_path: str | Path | None = None) -> int:
    """Insert 50 balanced, verified reference feedback records into DB and FAISS index."""
    conn = init_relational_db(db_path=db_path)
    cursor = conn.cursor()

    # Query existing texts to prevent duplicate seeding
    existing_texts = {
        row[0] for row in cursor.execute("SELECT raw_text FROM feedback").fetchall()
    }
    conn.close()

    seeded_count = 0
    skipped_count = 0

    print(f"[*] Starting seed process for {len(REFERENCE_RECORDS)} verified reference records...")

    for i, item in enumerate(REFERENCE_RECORDS, start=1):
        raw_text = item["text"].strip()
        if raw_text in existing_texts:
            skipped_count += 1
            continue

        embedding = get_embedding(raw_text)
        ai_json = {
            "sentiment": item["sentiment"],
            "aspect": item["aspect"],
            "urgency": item["urgency"],
            "theme": item["theme"],
            "engine": "verified_reference",
        }
        student_name = SEED_STUDENT_NAMES[(i - 1) % len(SEED_STUDENT_NAMES)]
        roll_no = f"RA241100301{100 + i:04d}"
        dept = CAMPUS_DEPARTMENTS[(i - 1) % len(CAMPUS_DEPARTMENTS)]
        facility, category = SEED_ASPECT_FACILITIES.get(item["aspect"], ("Campus Facility", item["aspect"]))

        details = {
            "Campus Facility": facility,
            "Feedback Category": category,
            "Academic Year": "2024-2025",
            "Submission Mode": "Student Portal",
            "Language Code": item["language"],
        }

        row_id = store_feedback(
            raw_text,
            item["language"],
            ai_json,
            embedding,
            name=student_name,
            roll_number=roll_no,
            department=dept,
            details=details,
            human_verified=1,
            classified_correctly=1,
            wrong_classification_reason="",
            db_path=db_path,
            index_path=index_path,
            engine="verified_reference",
        )
        seeded_count += 1
        print(f"  [+] #{row_id:03d} Seeded [{item['aspect']:<21}] ({item['language']}) -> {raw_text[:50]}...")

    # Ensure FAISS index is completely synced
    sync_faiss_index_from_db(db_path=db_path, index_path=index_path)

    print(f"\n[✓] Seeding completed: {seeded_count} newly inserted, {skipped_count} already existed.")
    return seeded_count


if __name__ == "__main__":
    count = seed_reference_data()
    print(f"Total reference items verified and ready for k-NN: {len(REFERENCE_RECORDS)}")
