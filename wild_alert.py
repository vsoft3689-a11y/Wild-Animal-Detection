import cv2
from ultralytics import YOLO
import time
import smtplib
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from email.mime.base import MIMEBase
from email import encoders
from dotenv import load_dotenv
import os

# --- Load environment variables ---
load_dotenv()

ADMIN_EMAIL = os.getenv("ADMIN_EMAIL")
SENDER_EMAIL = os.getenv("SENDER_EMAIL")
SENDER_PASSWORD = os.getenv("SENDER_PASSWORD")

# --- Model & Camera Setup ---
model = YOLO("yolov8n.pt")  # Replace with custom model if trained
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("❌ Error: Could not open camera.")
    exit()

# --- Config ---
wild_animals = ["elephant", "bear", "tiger", "lion", "zebra", "leopard", "wolf"]
dangerous_animals = ["tiger", "lion", "bear", "wolf", "leopard"]

last_alert_time = 0
alert_interval = 10  # seconds between email alerts
alert_display_duration = 5.0
alert_display_until = 0
current_alert_name = None
current_alert_conf = 0.0

# Folder to save detection images
CAPTURE_DIR = "captures"
os.makedirs(CAPTURE_DIR, exist_ok=True)


# --- Function: Save snapshot image ---
def save_detection_image(frame, animal_name):
    ts = time.strftime("%Y%m%d_%H%M%S")
    safe_name = "".join(c if c.isalnum() else "_" for c in animal_name)
    filename = f"{safe_name}_{ts}.jpg"
    path = os.path.join(CAPTURE_DIR, filename)
    cv2.imwrite(path, frame)
    return path


# --- Function: Send email alert with image attachment ---
def send_email_alert(animal_name, confidence, image_path):
    try:
        subject = f"🚨 Wild Animal Alert: {animal_name.upper()}"
        body = f"""
        ALERT: {animal_name.upper()} detected!
        Confidence: {confidence:.2f}
        Time: {time.ctime()}

        Please check the attached image for visual confirmation.
        """

        # Create email
        msg = MIMEMultipart()
        msg["From"] = SENDER_EMAIL
        msg["To"] = ADMIN_EMAIL
        msg["Subject"] = subject
        msg.attach(MIMEText(body, "plain"))

        # Attach image
        with open(image_path, "rb") as attachment:
            part = MIMEBase("application", "octet-stream")
            part.set_payload(attachment.read())
            encoders.encode_base64(part)
            part.add_header("Content-Disposition", f"attachment; filename={os.path.basename(image_path)}")
            msg.attach(part)

        # Send mail
        server = smtplib.SMTP("smtp.gmail.com", 587)
        server.starttls()
        server.login(SENDER_EMAIL, SENDER_PASSWORD)
        server.send_message(msg)
        server.quit()

        print(f"📧 Email sent: {animal_name.upper()} detected!")
    except Exception as e:
        print(f"⚠️ Error sending email: {e}")


print("✅ Live camera started... Press 'q' to quit.")


# --- Detection Loop ---
while True:
    ret, frame = cap.read()
    if not ret:
        print("⚠️ Frame not received. Exiting...")
        break

    results = model(frame, stream=True)

    for result in results:
        for box in result.boxes:
            cls = int(box.cls[0])
            conf = float(box.conf[0])
            name = model.names[cls]

            if conf > 0.5:
                x1, y1, x2, y2 = map(int, box.xyxy[0])

                # Draw bounding box
                color = (0, 255, 0)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, f"{name} {conf:.2f}", (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

                if name.lower() in wild_animals:
                    now = time.time()
                    alert_display_until = max(alert_display_until, now + alert_display_duration)
                    current_alert_name = name.upper()
                    current_alert_conf = conf

                    # Email alert (rate-limited)
                    if now - last_alert_time > alert_interval:
                        snapshot_path = save_detection_image(frame, name)
                        send_email_alert(name, conf, snapshot_path)
                        last_alert_time = now

    # Red alert banner on frame
    now = time.time()
    if now < alert_display_until and current_alert_name:
        banner_height = 80
        cv2.rectangle(frame, (0, 0), (frame.shape[1], banner_height), (0, 0, 255), -1)
        alert_text = f"ALERT: {current_alert_name} DETECTED | CONF: {current_alert_conf:.2f}"
        text_size, _ = cv2.getTextSize(alert_text, cv2.FONT_HERSHEY_SIMPLEX, 1, 2)
        text_x = (frame.shape[1] - text_size[0]) // 2
        text_y = (banner_height + text_size[1]) // 2
        cv2.putText(frame, alert_text, (text_x, text_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)

    cv2.imshow("🐾 Wild Animal Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("👋 Detection stopped.")
