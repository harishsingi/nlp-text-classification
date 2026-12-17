import random
TOPIC_TEMPLATES={
 "billing":[("invoice charged {amt} billing total wrong refund", "negative"),("billing statement clear invoice payment confirmed thanks","positive"),("payment charged card invoice question amount due","neutral")],
 "delivery":[("package arrived late delivery tracking never updated","negative"),("delivery arrived early package perfect tracking accurate","positive"),("package delivery scheduled tracking shows transit today","neutral")],
 "account_access":[("cannot log in account locked password reset fails","negative"),("log in works account access restored password reset helped","positive"),("account login page password reset link sent today","neutral")],
 "product_feedback":[("product quality poor dashboard slow crashes often","negative"),("love product dashboard excellent quality easy use great","positive"),("product dashboard updated interface changed this week","neutral")],
 "feature_request":[("please add export feature download reports needed","neutral"),("would love feature dark mode please add support","positive"),("feature missing export please add integration request","neutral")],
}
def generate(n_per_combo=12, seed=42):
    rng=random.Random(seed); rows=[]; i=0
    for topic, combos in TOPIC_TEMPLATES.items():
        for template, sentiment in combos:
            for _ in range(n_per_combo):
                i+=1
                text=template.replace("{amt}","twice")
                # light word-order / filler variation, deterministic
                extra=rng.choice([""," today"," again"," please"," now"])
                rows.append({"post_id":f"s{i:04d}","text":text+extra,"topic":topic,"sentiment":sentiment})
    rng.shuffle(rows); return rows
