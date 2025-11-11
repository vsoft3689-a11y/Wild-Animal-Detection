# 🐾 Wild Animal Detection & Alert System  

A real-time **AI-powered wild animal detection system** using **YOLOv8**, **OpenCV**, and **Flask/Python**.  
This project detects wild animals from a live camera feed, raises visual alerts, sends **email notifications**, and attaches the captured image automatically.

---

## 🚀 Features

✅ Detects animals like **tiger, lion, bear, wolf, leopard, elephant, zebra**, etc.  
✅ Displays **live camera feed** with bounding boxes and red alert banner.  
✅ Sends **email alerts** (with attached snapshot).  
✅ Stores all detected images in a local `captures/` folder.  
✅ Keeps all credentials **hidden securely** using a `.env` file.  
✅ Can be extended for custom-trained animal datasets.

---

## 🧩 Tech Stack

- **Python 3.10+**
- **YOLOv8 (Ultralytics)**
- **OpenCV**
- **SMTP (Email Alerts)**
- **dotenv (for environment variables)**

---


---

## ⚙️ Installation & Setup
python -m venv .venv
.\.venv\Scripts\activate

pip install ultralytics opencv-python python-dotenv

ADMIN_EMAIL=your_admin_email@example.com
SENDER_EMAIL=your_sender_email@gmail.com
SENDER_PASSWORD=your_app_password

python wild_alert.py


### 1️⃣ Clone the Repository
```bash
git clone https://github.com/<your-username>/wild-animal-detection.git
cd wild-animal-detection


