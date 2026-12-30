import os, json, urllib.request, urllib.parse
tok=os.environ["TELEGRAM_BOT_TOKEN"]; chat=os.environ["TELEGRAM_CHAT_ID"]
msgs=json.load(open("tools/resend_msgs.json"))
for m in msgs:
    data=urllib.parse.urlencode({"chat_id":chat,"text":m}).encode()
    r=urllib.request.urlopen(f"https://api.telegram.org/bot{tok}/sendMessage",data)
    print(json.loads(r.read())["ok"])
