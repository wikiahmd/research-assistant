from typing import Type

import requests
from bs4 import BeautifulSoup
from crewai.tools import BaseTool
from ddgs import DDGS
from pydantic import BaseModel, Field


class SearchInput(BaseModel):
    query: str = Field(
        ...,
        description="The topic or keywords to search for on the web.",
    )


class DuckDuckGoSearchTool(BaseTool):
    name: str = "DuckDuckGo Web Search"
    description: str = (
        "Searches the web and returns up to 3 results with each result's "
        "title, URL, and a short description."
    )
    args_schema: Type[BaseModel] = SearchInput

    def _run(self, query: str) -> str:
        try:
            results = DDGS().text(query, max_results=3)

            if not results:
                return "No search results found."

            formatted_results = []
            for result in results:
                title = result.get("title", "N/A")
                url = result.get("href", "N/A")
                description = result.get("body", "N/A")

                description = description[:350]

                formatted_results.append(
                    f"Title: {title}\n"
                    f"URL: {url}\n"
                    f"Description: {description}"
                )

            return "\n\n".join(formatted_results)

        except Exception as error:
            return f"Search failed: {error}"


class ScrapeInput(BaseModel):
    url: str = Field(
        ...,
        description="The full URL of a webpage to extract text from.",
    )


class LimitedWebsiteScrapeTool(BaseTool):
    name: str = "Limited Website Scraper"
    description: str = (
        "Extracts a short text preview from a webpage URL. "
        "Use it only for the two most relevant search results. "
        "It returns at most 2500 characters per page."
    )
    args_schema: Type[BaseModel] = ScrapeInput

    def _run(self, url: str) -> str:
        try:
            response = requests.get(
                url,
                headers={"User-Agent": "Mozilla/5.0 (compatible; ResearchAssistant/1.0)"},
                timeout=15,
            )
            response.raise_for_status()

            soup = BeautifulSoup(response.text, "html.parser")

            for element in soup(
                ["script", "style", "nav", "footer", "header", "noscript", "svg"]
            ):
                element.decompose()

            page_title = soup.title.get_text(" ", strip=True) if soup.title else url
            page_text = " ".join(soup.get_text(" ", strip=True).split())

            page_text = page_text[:2500]

            if not page_text:
                return f"No readable page text found at: {url}"

            return (
                f"Page title: {page_title}\n"
                f"URL: {url}\n"
                f"Extracted text (limited preview):\n{page_text}"
            )

        except Exception as error:
            return f"Could not scrape {url}: {error}"
