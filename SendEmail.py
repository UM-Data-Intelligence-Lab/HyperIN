# ====================================================================
# 邮件通知：把训练/测试的完成结果或失败信息以纯文本发送
# ====================================================================
import os
import smtplib
from email.mime.text import MIMEText

# 隐私信息：真实邮箱与授权码不入库，从环境变量读取
SENDER_EMAIL = os.environ.get("SENDER_EMAIL", "")
RECEIVER_EMAIL = os.environ.get("RECEIVER_EMAIL", "")
SMTP_PASSWORD = os.environ.get("SMTP_PASSWORD", "")


def send_email(subject: str, body: str) -> None:
    email = MIMEText(body, "plain", "utf-8")
    email["From"] = SENDER_EMAIL
    email["To"] = RECEIVER_EMAIL
    email["Subject"] = subject
    try:
        with smtplib.SMTP_SSL(host="smtp.qq.com", port=465) as smtp_server:
            smtp_server.login(user=SENDER_EMAIL, password=SMTP_PASSWORD)
            smtp_server.sendmail(from_addr=SENDER_EMAIL, to_addrs=RECEIVER_EMAIL, msg=email.as_string())
    except Exception as error:
        print(f"邮件发送失败：{error}")
