
import requests
from bs4 import BeautifulSoup
import csv
from urllib.parse import urljoin
import time

# Starting website
url = "https://books.toscrape.com/"

page_number = 1
total_books = 0

# Reuse website connection
session = requests.Session()

# Create CSV file
with open("books.csv", "w", newline="", encoding="utf-8") as file:

    writer = csv.writer(file)

    # Six column headings
    writer.writerow([
        "Title",
        "Price",
        "Availability",
        "Rating",
        "Category",
        "Book URL"
    ])

    # Visit all listing pages
    while url:

        print("Scraping page:", page_number)

        response = session.get(url, timeout=20)

        if response.status_code != 200:
            print("Unable to open listing page:", url)
            break

        soup = BeautifulSoup(response.text, "html.parser")

        books = soup.find_all("article", class_="product_pod")

        for book in books:

            # Extract basic details
            title = book.h3.a["title"]

            price = book.find(
                "p", class_="price_color"
            ).get_text(strip=True)

            availability = book.find(
                "p", class_="instock availability"
            ).get_text(strip=True)

            rating = book.find(
                "p", class_="star-rating"
            )["class"][1]

            # Extract complete book URL
            book_link = book.h3.a["href"]
            book_url = urljoin(url, book_link)

            # Open individual book page to get category
            category = "Unknown"

            try:
                time.sleep(0.2)

                detail_response = session.get(
                    book_url, timeout=20
                )

                if detail_response.status_code == 200:

                    detail_soup = BeautifulSoup(
                        detail_response.text,
                        "html.parser"
                    )

                    category_element = detail_soup.select_one(
                        "ul.breadcrumb li:nth-of-type(3) a"
                    )

                    if category_element:
                        category = category_element.get_text(
                            strip=True
                        )

            except requests.RequestException:
                print("Could not get category for:", title)

            # Save all six details
            writer.writerow([
                title,
                price,
                availability,
                rating,
                category,
                book_url
            ])

            total_books += 1

        # Find next listing page
        next_button = soup.select_one("li.next a")

        if next_button:
            url = urljoin(url, next_button["href"])
            page_number += 1
        else:
            url = None

print("\nScraping completed!")
print("Total pages:", page_number)
print("Total books:", total_books)
print("CSV file: books.csv")
