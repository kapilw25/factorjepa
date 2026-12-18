# 📄 Official reviews: how a new one is added

| 🧩 Step | ✅ Rule |
|---|---|
| 📥 Paste | Paste the OpenReview page or e-mail as one .md per venue; keep the submitted PDF beside it (names below) |
| 🔍 PDF check | `pdftotext -l 1` shows the submitted title; no two PDFs here share an md5 |
| ✂️ Remove | Site menus, author names and affiliations, the logged-in user, any e-mail ([removed]) |
| 🗂️ Format | Headings, sub-headings, bullets and emojis only; every review word kept |
| ➗ Math | `[math lost in copy]` where the paste dropped a symbol |
| 🧪 Word check | the word check script (below): removed runs are only menus, names, e-mails |
| 🖼️ Cards | One ELI5 card per reviewer point in the [cards file](visuals/cards.json), rendered and inserted by the research-skills skill for syncing official reviews |
| 📝 TODOs | One row per issue in the [review TODOs](TODOs.md), and an R row in the living [TODOs](../TODOs.md) for a critique no task answers |
| 🏁 Venue | Record the decision and a link to the review in the venue table |

Names: `<venue>_review.md` and `<venue>_submitted_frozen.pdf`. Word check: `python3 -I overleaf/official_review/check_review_words.py <raw paste> <formatted .md>`. TODOs: [overleaf/TODOs.md](../TODOs.md).

🧒 ELI5: copy the reviews, tidy them without changing a word, then give every complaint its own to-do line.

Owner picks Sat Dec 12 2026 ~10:10 PM PST (LoyalAgents, MATH4AI and Cog2Soc reviews): mark math gaps, commit and push like the
earlier reviews, one TODO row per critique. Found that day: the LoyalAgents PDF was a copy of the Cog2Soc PDF (same md5), hence
the PDF check.
