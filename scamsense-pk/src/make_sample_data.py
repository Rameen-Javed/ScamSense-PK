"""Creates SYNTHETIC demo data so the pipeline can be tested without downloading anything.
Do NOT report results from this data - use the real Mendeley / Zenodo files."""
import random
from pathlib import Path
import pandas as pd

random.seed(7)
OUT = Path(__file__).resolve().parents[1] / "data" / "sample"
OUT.mkdir(parents=True, exist_ok=True)
names = ["Ali", "Sara", "Hamza", "Ayesha", "Usman", "Bilal", "Hina", "Zain"]
places = ["Rawalpindi", "Lahore", "campus", "the library", "Saddar", "home"]
times = ["5pm", "tomorrow", "tonight", "at 9", "after Asr", "on Friday"]
amts = ["5000", "25000", "100000", "1500", "50000"]
doms = ["bit.ly/x{}", "jazz-reward{}.xyz", "ep-verify{}.top", "www.bank-pk{}.info"]

def d(): return random.choice(doms).format(random.randint(10, 99999))
def ph(): return f"03{random.randint(0,4)}{random.randint(0,9)}{random.randint(1000000,9999999)}"

ham = [lambda: f"Hi {random.choice(names)}, are we meeting {random.choice(times)} in {random.choice(places)}?",
       lambda: f"Assignment submission is {random.choice(times)}. Please upload it on the portal.",
       lambda: f"Your Jazz package of Rs {random.choice(amts)} has been activated. Thank you.",
       lambda: f"Bhai {random.choice(times)} ghar aa jana, khana sath khayenge.",
       lambda: f"Thanks {random.choice(names)}, I will call you {random.choice(times)}.",
       lambda: f"Your parcel arrives {random.choice(times)}. Call rider on {ph()} if needed."]
spam = [lambda: f"Buy 1 get 1 free! Huge sale at our shop in {random.choice(places)} until {random.choice(times)}.",
        lambda: f"Special offer: load bonus Rs {random.choice(amts)} extra. Dial *123# now. Offer ends {random.choice(times)}.",
        lambda: f"Get 3GB internet for just Rs 99! Subscribe by replying YES. Limited offer.",
        lambda: f"Win exciting discounts on mobiles. Visit our store {random.choice(places)} today!",
        lambda: f"Join our trading course and earn daily. Call {ph()} for free demo."]
smish = [lambda: f"Congratulations! You won Rs {random.choice(amts)} in BISP Ehsaas program. Click {d()} to claim now.",
         lambda: f"Your bank account will be blocked today. Verify your CNIC and OTP at {d()} immediately.",
         lambda: f"JazzCash alert: Rs {random.choice(amts)} received. Send your OTP code to {ph()} to confirm.",
         lambda: f"Easypaisa account suspended. Update your PIN and password here {d()} urgent.",
         lambda: f"Mubarak ho! Aap ne Rs {random.choice(amts)} ka inaam jeeta hai. Link par click karen {d()} fori."]
ru_ham = [lambda: f"Yaar {random.choice(times)} milte hain {random.choice(places)} mein, theek hai?",
          lambda: f"Assalam o alaikum, kal ka paper {random.choice(times)} hai, tayari kar lena.",
          lambda: f"Aapka balance Rs {random.choice(amts)} hai. Shukriya."]
ru_scam = [lambda: f"Aap ka account band ho jayega. Apna OTP aur CNIC {d()} par fori tasdeeq karen.",
           lambda: f"Mubarak ho! Aap ne inaam jeeta hai Rs {random.choice(amts)}. {d()} par click karen.",
           lambda: f"Easypaisa account block hai, pin bhejain {ph()} par warna band ho jayega."]

def make(gens, n):
    return [random.choice(gens)() for _ in range(n)]

rows = [(t, "ham") for t in make(ham, 1400)] + [(t, "spam") for t in make(spam, 350)] + [(t, "Smishing") for t in make(smish, 300)]
random.shuffle(rows)
pd.DataFrame(rows, columns=["TEXT", "LABEL"]).to_csv(OUT / "sample_main.csv", index=False)
ru = [(t, "ham") for t in make(ru_ham + ham[:2], 150)] + [(t, "phishing") for t in make(ru_scam + smish[:2], 150)]
random.shuffle(ru)
pd.DataFrame(ru, columns=["text", "label"]).to_csv(OUT / "sample_roman_urdu.csv", index=False)
print("wrote synthetic samples to", OUT)
