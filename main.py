import os
from dotenv import load_dotenv
from crewai import Agent, Task, Crew, Process
from search_tool import DuckDuckGoSearchTool, LimitedWebsiteScrapeTool

load_dotenv()

if not os.getenv("GROQ_API_KEY"):
    raise ValueError("GROQ_API_KEY is missing from .env")

search_tool = DuckDuckGoSearchTool()
scrape_tool = LimitedWebsiteScrapeTool()

researcher = Agent(
    role="Professional Web Researcher",
    goal=(
        "Research the user's topic using a small number of reliable, "
        "up-to-date web sources. Extract useful findings and evidence."
    ),
    backstory=(
        "You are an experienced web researcher. You find credible sources, "
        "check evidence, distinguish facts from opinions, and write clear "
        "research briefs. You never invent statistics or citations."
    ),

    llm="groq/qwen/qwen3.8-27b",

    tools=[search_tool, scrape_tool],
    verbose=True,
    allow_delegation=False,
    max_iter=5,
)

research_task = Task(
    description="""
Research this topic: {topic}

Use the DuckDuckGo tool to find up to 3 useful sources.
Then scrape no more than 2 of the most relevant pages using the website
scraping tool. Do not repeatedly search or scrape the same pages.

Write a concise research brief with these sections:

1. Title
2. Overview
   - Briefly explain the topic.
3. Key Findings
   - Give 5 important findings as bullet points.
4. Supporting Facts and Data
   - Include relevant statistics, evidence, examples, dates and context.
   - Do not invent figures. If reliable figures are unavailable, say so.
5. Sources
   - Give the title and direct URL for each source actually used.
6. Conclusion
   - Summarize the main insights.

Prioritize recent and reliable sources. Cross-check important claims
where possible. Clearly distinguish established facts from opinions.
Keep the whole brief concise. Do not reproduce long passages from websites.
""",
    expected_output=(
        "A concise Markdown research brief with a title, overview, "
        "5 key findings, supporting facts and data, source titles and URLs, "
        "and a conclusion."
    ),
    agent=researcher,
    output_file="research_brief.md",
)

crew = Crew(
    agents=[researcher],
    tasks=[research_task],
    process=Process.sequential,
    verbose=True,
)

if __name__ == "__main__":
    print("\n========================================\n")
    print("       CREWAI RESEARCH ASSISTANT")
    print("\n========================================\n")

    topic = input("Enter your research topic: ").strip()

    if not topic:
        print("Please enter a valid research topic.")
    else:
        print("\nResearching your topic. Please wait...\n")
        result = crew.kickoff(inputs={"topic": topic})

        print("\n============ RESEARCH BRIEF ===============\n")
        print(result.raw)
        print("\n====================================")
        print("Research saved to research_brief.md")
        print("======================================")
