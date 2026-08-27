"""Riftbound TCG canonical-card scraper + manifest builder.

Card list below: 35 cards randomly sampled (seed 20260825) from the
Origins base-card catalog on riftbound.gg, matched against tcgodds.com's
image index by normalized name. This is still a placeholder, not the
user's real collection (which wasn't available at build time) -- replace
with your own owned cards before photographing for Day 1, then re-run
this script to rebuild the manifest.

Images here are ~200px thumbnails (fine for a code-correctness smoke
test) -- find a higher-resolution source before a real training run.
"""
import csv
import hashlib
import os
import re
import time
import urllib.request

CARDS = [
    # (name, rarity, source_image_url)
    ("Adaptatron", "Uncommon", "https://img.tcgodds.com/cards/652832_200w.jpg"),
    ("Ahri, Alluring", "Rare", "https://img.tcgodds.com/cards/652842_200w.jpg"),
    ("Anivia, Primal", "Rare", "https://img.tcgodds.com/cards/652932_200w.jpg"),
    ("Blastcone Fae", "Uncommon", "https://img.tcgodds.com/cards/652878_200w.jpg"),
    ("Blind Fury", "Rare", "https://img.tcgodds.com/cards/652796_200w.jpg"),
    ("Brazen Buccaneer", "Common", "https://img.tcgodds.com/cards/652772_200w.jpg"),
    ("Caitlyn, Patrolling", "Rare", "https://img.tcgodds.com/cards/652845_200w.jpg"),
    ("Calm Rune", "Common", "https://img.tcgodds.com/cards/652817_200w.jpg"),
    ("Carnivorous Snapvine", "Rare", "https://img.tcgodds.com/cards/652933_200w.jpg"),
    ("Consult the Past", "Common", "https://img.tcgodds.com/cards/652863_200w.jpg"),
    ("Defy", "Common", "https://img.tcgodds.com/cards/652821_200w.jpg"),
    ("Disintegrate", "Common", "https://img.tcgodds.com/cards/652775_200w.jpg"),
    ("Eclipse Herald", "Uncommon", "https://img.tcgodds.com/cards/652835_200w.jpg"),
    ("En Garde", "Common", "https://img.tcgodds.com/cards/652822_200w.jpg"),
    ("Falling Comet", "Common", "https://img.tcgodds.com/cards/652865_200w.jpg"),
    ("Herald of Scales", "Uncommon", "https://img.tcgodds.com/cards/652924_200w.jpg"),
    ("Malzahar, Fanatic", "Rare", "https://img.tcgodds.com/cards/652895_200w.jpg"),
    ("Meditation", "Common", "https://img.tcgodds.com/cards/652824_200w.jpg"),
    ("Mistfall", "Rare", "https://img.tcgodds.com/cards/652937_200w.jpg"),
    ("Noxus Saboteur", "Uncommon", "https://img.tcgodds.com/cards/652789_200w.jpg"),
    ("Orb of Regret", "Common", "https://img.tcgodds.com/cards/652871_200w.jpg"),
    ("Progress Day", "Rare", "https://img.tcgodds.com/cards/652896_200w.jpg"),
    ("Reinforce", "Uncommon", "https://img.tcgodds.com/cards/652838_200w.jpg"),
    ("Riptide Rex", "Common", "https://img.tcgodds.com/cards/652873_200w.jpg"),
    ("Scrapyard Champion", "Uncommon", "https://img.tcgodds.com/cards/652791_200w.jpg"),
    ("Sky Splitter", "Common", "https://img.tcgodds.com/cards/652785_200w.jpg"),
    ("Solari Shieldbearer", "Common", "https://img.tcgodds.com/cards/652827_200w.jpg"),
    ("Solari Shrine", "Rare", "https://img.tcgodds.com/cards/652849_200w.jpg"),
    ("Spoils of War", "Uncommon", "https://img.tcgodds.com/cards/652928_200w.jpg"),
    ("Taric, Protector", "Rare", "https://img.tcgodds.com/cards/652851_200w.jpg"),
    ("Time Warp", "Epic", "https://img.tcgodds.com/cards/652905_200w.jpg"),
    ("Unchecked Power", "Epic", "https://img.tcgodds.com/cards/652906_200w.jpg"),
    ("Void Seeker", "Uncommon", "https://img.tcgodds.com/cards/652795_200w.jpg"),
    ("Volibear, Furious", "Epic", "https://img.tcgodds.com/cards/652815_200w.jpg"),
    ("Wraith of Echoes", "Rare", "https://img.tcgodds.com/cards/652900_200w.jpg"),
    # +40 expansion: next 40 non-Showcase cards from tcgodds.com's Origins
    # checklist (https://tcgodds.com/riftbound/origins/cards/) not already
    # above, taken in checklist order, IDs verified live (HTTP 200, image/jpeg).
    ("Blazing Scorcher", "Common", "https://img.tcgodds.com/cards/652771_200w.jpg"),
    ("Chemtech Enforcer", "Common", "https://img.tcgodds.com/cards/652773_200w.jpg"),
    ("Cleave", "Common", "https://img.tcgodds.com/cards/652774_200w.jpg"),
    ("Flame Chompers", "Common", "https://img.tcgodds.com/cards/652776_200w.jpg"),
    ("Fury Rune", "Common", "https://img.tcgodds.com/cards/652777_200w.jpg"),
    ("Get Excited!", "Common", "https://img.tcgodds.com/cards/652779_200w.jpg"),
    ("Hextech Ray", "Common", "https://img.tcgodds.com/cards/652780_200w.jpg"),
    ("Legion Rearguard", "Common", "https://img.tcgodds.com/cards/652781_200w.jpg"),
    ("Magma Wurm", "Common", "https://img.tcgodds.com/cards/652782_200w.jpg"),
    ("Noxus Hopeful", "Common", "https://img.tcgodds.com/cards/652783_200w.jpg"),
    ("Pouty Poro", "Common", "https://img.tcgodds.com/cards/652784_200w.jpg"),
    ("Captain Farron", "Uncommon", "https://img.tcgodds.com/cards/652786_200w.jpg"),
    ("Dangerous Duo", "Uncommon", "https://img.tcgodds.com/cards/652787_200w.jpg"),
    ("Iron Ballista", "Uncommon", "https://img.tcgodds.com/cards/652788_200w.jpg"),
    ("Raging Soul", "Uncommon", "https://img.tcgodds.com/cards/652790_200w.jpg"),
    ("Sun Disc", "Uncommon", "https://img.tcgodds.com/cards/652792_200w.jpg"),
    ("Thermo Beam", "Uncommon", "https://img.tcgodds.com/cards/652793_200w.jpg"),
    ("Unlicensed Armory", "Uncommon", "https://img.tcgodds.com/cards/652794_200w.jpg"),
    ("Brynhir Thundersong", "Rare", "https://img.tcgodds.com/cards/652797_200w.jpg"),
    ("Darius, Trifarian", "Rare", "https://img.tcgodds.com/cards/652798_200w.jpg"),
    ("Draven, Showboat", "Rare", "https://img.tcgodds.com/cards/652800_200w.jpg"),
    ("Falling Star", "Rare", "https://img.tcgodds.com/cards/652801_200w.jpg"),
    ("Jinx, Demolitionist", "Rare", "https://img.tcgodds.com/cards/652802_200w.jpg"),
    ("Raging Firebrand", "Rare", "https://img.tcgodds.com/cards/652804_200w.jpg"),
    ("Ravenborn Tome", "Rare", "https://img.tcgodds.com/cards/652805_200w.jpg"),
    ("Shakedown", "Rare", "https://img.tcgodds.com/cards/652806_200w.jpg"),
    ("Tryndamere, Barbarian", "Rare", "https://img.tcgodds.com/cards/652807_200w.jpg"),
    ("Vayne, Hunter", "Rare", "https://img.tcgodds.com/cards/652808_200w.jpg"),
    ("Vi, Destructive", "Rare", "https://img.tcgodds.com/cards/652809_200w.jpg"),
    ("Immortal Phoenix", "Epic", "https://img.tcgodds.com/cards/652810_200w.jpg"),
    ("Kadregrin the Infernal", "Epic", "https://img.tcgodds.com/cards/652811_200w.jpg"),
    ("Kai'Sa, Survivor", "Epic", "https://img.tcgodds.com/cards/652812_200w.jpg"),
    ("Seal of Rage", "Epic", "https://img.tcgodds.com/cards/652814_200w.jpg"),
    ("Charm", "Common", "https://img.tcgodds.com/cards/652819_200w.jpg"),
    ("Clockwork Keeper", "Common", "https://img.tcgodds.com/cards/652820_200w.jpg"),
    ("Find Your Center", "Common", "https://img.tcgodds.com/cards/652823_200w.jpg"),
    ("Playful Phantom", "Common", "https://img.tcgodds.com/cards/652825_200w.jpg"),
    ("Rune Prison", "Common", "https://img.tcgodds.com/cards/652826_200w.jpg"),
    ("Stalwart Poro", "Common", "https://img.tcgodds.com/cards/652828_200w.jpg"),
    ("Stand United", "Common", "https://img.tcgodds.com/cards/652829_200w.jpg"),
]

ROOT = os.path.dirname(os.path.abspath(__file__))
IMAGES_DIR = os.path.join(ROOT, "data", "images")
MANIFEST_PATH = os.path.join(ROOT, "data", "manifest.csv")
USER_AGENT = "riftbound-classifier-portfolio-project/1.0 (personal, non-commercial)"


def slugify(name):
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def fetch(url):
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=15) as resp:
        return resp.read()


FIELDNAMES = ["card_id", "name", "local_path", "capture_type"]


def load_existing_manifest():
    """Read the current manifest, if any. Returns (existing_canonical_names, next_id, needs_header)."""
    if not os.path.exists(MANIFEST_PATH):
        return set(), 0, True
    with open(MANIFEST_PATH, newline="") as f:
        rows = list(csv.DictReader(f))
    existing_canonical = {r["name"].strip().lower() for r in rows if r["capture_type"] == "canonical"}
    # ponytail: card_id is a flat "card_NNN" sequence across the whole file
    # (canonical and photo rows share one counter), so the next id must be
    # max(existing) + 1, not len(CARDS) -- reusing an id would collide with
    # an existing photo row appended after the original 35 canonical ones.
    used_nums = [int(r["card_id"].split("_")[1]) for r in rows if r["card_id"].startswith("card_")]
    next_id = max(used_nums, default=-1) + 1
    return existing_canonical, next_id, False


def scrape():
    os.makedirs(IMAGES_DIR, exist_ok=True)
    existing_canonical, next_id, needs_header = load_existing_manifest()

    new_rows = []
    seen_hashes = set()
    for name, rarity, url in CARDS:
        if name.strip().lower() in existing_canonical:
            print(f"skip {name}: already present as canonical")
            continue

        card_id = f"card_{next_id:03d}"
        try:
            data = fetch(url)
        except Exception as e:
            print(f"skip {name}: {e}")
            continue

        content_hash = hashlib.sha256(data).hexdigest()
        if content_hash in seen_hashes:
            print(f"dup skip {name} (matches an earlier image)")
            continue
        seen_hashes.add(content_hash)

        ext = os.path.splitext(url)[1] or ".jpg"
        filename = f"{card_id}_{slugify(name)}{ext}"
        with open(os.path.join(IMAGES_DIR, filename), "wb") as f:
            f.write(data)

        new_rows.append({
            "card_id": card_id,
            "name": name,
            "local_path": os.path.join("data", "images", filename),
            "capture_type": "canonical",
        })
        next_id += 1
        time.sleep(1.5)  # throttle: ~1 req per 1.5s per tcgodds.com robots.txt (Allow: /, no crawl-delay set)

    # True OS-level append: the file is not opened for writing at all unless
    # there is something new to add, so pre-existing bytes (including rows
    # added by hand outside this script, with their own quoting/line-ending
    # quirks) are never touched, re-serialized, or reordered.
    if new_rows:
        mode = "w" if needs_header else "a"
        with open(MANIFEST_PATH, mode, newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDNAMES, lineterminator="\n")
            if needs_header:
                writer.writeheader()
            writer.writerows(new_rows)

    print(f"added {len(new_rows)} new row(s) to {MANIFEST_PATH}")
    return new_rows


if __name__ == "__main__":
    scrape()
