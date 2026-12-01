"""Very frequent Persian function words that add noise to an OR-style query.

Deliberately short and conservative: words that can carry meaning in legal or
organizational text («هر», «یک», «حداقل», «ماده») are NOT listed.
"""

PERSIAN_STOPWORDS = frozenset({
    "و", "در", "به", "از", "که", "این", "آن", "را", "با", "برای", "تا", "یا",
    "هم", "است", "بود", "شد", "می", "ها", "های", "نیز", "آیا", "چه", "چند",
    "چیست", "کدام", "کجا", "چرا", "چگونه", "چطور", "باید", "شود", "شده",
    "کرد", "کند", "دارد", "دارند", "بر", "اند", "ای", "ام", "ات", "اش",
    "مورد", "خود", "اینکه", "آنکه", "هستند", "هست", "بین", "بعد", "قبل",
})
