import smtplib
import os
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from email.mime.image import MIMEImage
from datetime import datetime

# Import cấu hình email
try:
    from email_config import SENDER_EMAIL, RECIPIENT_EMAIL, APP_PASSWORD
except ImportError:
    # Fallback nếu không tìm thấy file cấu hình
    SENDER_EMAIL = os.getenv('SENDER_EMAIL', 'sender@gmail.com')
    RECIPIENT_EMAIL = os.getenv('RECIPIENT_EMAIL', 'receiver@gmail.com')
    APP_PASSWORD = os.getenv('APP_PASSWORD', 'aaa bbbb cccc dddd')


def send_email_alert(vehicle_id, violation_type, fine_amount):
    try:
        # Format số tiền phạt
        formatted_fine = f"{fine_amount:,} VNĐ".replace(",", ".")

        # Tạo email multipart
        msg = MIMEMultipart("related")
        msg['Subject'] = 'Traffic Violation Detected'
        msg['From'] = SENDER_EMAIL
        msg['To'] = RECIPIENT_EMAIL

        # Nội dung HTML
        html = f"""
        <html>
        <body style='font-family: Arial, sans-serif; line-height: 1.6; color: #333;'>
            <div style='max-width: 600px; margin: 0 auto; padding: 20px; border: 1px solid #ddd; border-radius: 10px;'>
                <h2 style='color: #d32f2f; text-align: center; border-bottom: 2px solid #d32f2f; padding-bottom: 10px;'>
                    🚨 PHÁT HIỆN VI PHẠM GIAO THÔNG
                </h2>
                
                <div style='background-color: #fff3e0; padding: 15px; border-radius: 5px; margin: 20px 0;'>
                    <h3 style='color: #e65100; margin-top: 0;'>📋 Thông tin vi phạm</h3>
                    <p><strong>🆔 Biển số xe:</strong></p>
                    <img src="cid:plate_img" style="width:100px; border:1px solid #ccc; border-radius:2px;" />
                    <p><strong>⚠️ Loại vi phạm:</strong> {violation_type}</p>
                    <p><strong>💰 Số tiền phạt:</strong> <span style='color: #d32f2f; font-weight: bold; font-size: 18px;'>{formatted_fine}</span></p>
                    <p><strong>📅 Thời gian:</strong> {datetime.now().strftime('%d/%m/%Y %H:%M:%S')}</p>
                </div>
                
                <div style='background-color: #e8f5e8; padding: 15px; border-radius: 5px; margin: 20px 0;'>
                    <h3 style='color: #2e7d32; margin-top: 0;'>📜 Quy định pháp luật</h3>
                    <p>Vi phạm này được xử lý theo <strong>Nghị định 168/2024/NĐ-CP</strong> về xử phạt vi phạm hành chính trong lĩnh vực giao thông đường bộ.</p>
                    <p>Bạn có thể nộp phạt tại các điểm giao dịch của ngân hàng hoặc qua ứng dụng thanh toán điện tử.</p>
                </div>
                
                <div style='background-color: #e3f2fd; padding: 15px; border-radius: 5px; margin: 20px 0;'>
                    <h3 style='color: #1565c0; margin-top: 0;'>🛡️ An toàn giao thông</h3>
                    <p>Tuân thủ luật giao thông là trách nhiệm của mỗi công dân để đảm bảo an toàn cho bản thân và cộng đồng.</p>
                    <p><strong>Hãy lái xe an toàn, tuân thủ tốc độ quy định!</strong></p>
                </div>
                
                <hr style='border: none; border-top: 1px solid #ddd; margin: 30px 0;'>
                <p style='text-align: center; color: #666; font-size: 14px;'>
                    <strong>Hệ thống Phát hiện Vi phạm Giao thông Tự động</strong><br>
                    📧 Email này được gửi tự động, vui lòng không trả lời
                </p>
            </div>
        </body>
        </html>
        """

        # Gắn HTML vào email
        msg.attach(MIMEText(html, "html"))

        # Nếu vehicle_id là đường dẫn ảnh → attach ảnh
        if os.path.exists(vehicle_id):
            with open(vehicle_id, "rb") as f:
                img_data = f.read()
                image = MIMEImage(img_data)
                image.add_header("Content-ID", "<plate_img>")
                msg.attach(image)

        # Gửi email
        with smtplib.SMTP('smtp.gmail.com', 587) as server:
            server.starttls()
            server.login(SENDER_EMAIL, APP_PASSWORD)
            server.send_message(msg)

        print(f"✅ Email sent successfully with image: {vehicle_id}")
        return True

    except smtplib.SMTPAuthenticationError:
        print("❌ Failed: Authentication error (check email & app password).")
    except smtplib.SMTPConnectError:
        print("❌ Failed: Cannot connect to SMTP server.")
    except Exception as e:
        print(f"❌ Failed to send email: {e}")
    return False
