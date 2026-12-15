"""Turn a short-lived user token (Graph API Explorer) into a non-expiring Page token.

  python scripts/get_facebook_token.py APP_ID APP_SECRET SHORT_LIVED_USER_TOKEN

Prints FB_PAGE_ID and FB_PAGE_TOKEN for each Page you manage. Paste them into GitHub secrets."""
import sys

import requests

V = "v25.0"


def main():
    app_id, app_secret, short = sys.argv[1:4]
    r = requests.get(f"https://graph.facebook.com/{V}/oauth/access_token", params={
        "grant_type": "fb_exchange_token", "client_id": app_id, "client_secret": app_secret,
        "fb_exchange_token": short}, timeout=60)
    r.raise_for_status()
    long_user = r.json()["access_token"]
    pages = requests.get(f"https://graph.facebook.com/{V}/me/accounts", params={"access_token": long_user},
                         timeout=60).json()
    for p in pages.get("data", []):
        print(f"\nPage: {p['name']}\n  FB_PAGE_ID    = {p['id']}\n  FB_PAGE_TOKEN = {p['access_token']}")
    if not pages.get("data"):
        print("No Pages found. Is the link a Page (not a personal profile), and did you grant pages_show_list?")


if __name__ == "__main__":
    main()
