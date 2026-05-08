"""
Multi-Domain Benchmark for MoA-Evo-T2S

基于 AwesomeSkill Foundation Track 的多领域任务生成
"""

import json
import random
from dataclasses import dataclass
from typing import List, Dict


# AwesomeSkill Foundation Track 领域定义
AWESOME_SKILL_DOMAINS = [
    "file-operations",
    "calendar",
    "code-assistance",
    "email",
    "data-analysis",
    "document-editing",
    "memory",
    "communication",
    "workflow-automation",
    "system-admin",
    "security",
    "web-browsing",
    "multimodal",
    "debugging",
    "planning",
]


@dataclass
class DomainTask:
    """多领域任务"""
    id: str
    domain: str
    instruction: str
    expected_pattern: str  # 成功时应该有的模式


class MultiDomainBenchmark:
    """
    生成多领域任务集

    每个领域生成 N 个任务，任务类型模拟真实场景
    """

    # 各领域的任务模板
    TASK_TEMPLATES = {
        "file-operations": [
            "Read the CSV file at {path} and calculate the sum of column '{col}'",
            "List all files in {dir} that were modified in the last 7 days",
            "Merge two JSON files into a single output file",
            "Convert {input_file} from CSV to JSON format",
            "Find and replace all occurrences of '{old}' with '{new}' in {file}",
        ],
        "calendar": [
            "Find all meetings scheduled for {person} this week",
            "Create a new meeting titled '{title}' at {time} for {duration} minutes",
            "Find available time slots for a 1-hour meeting with {people} tomorrow",
            "List all recurring meetings in the calendar",
            "Update the location of meeting '{title}' to '{location}'",
        ],
        "code-assistance": [
            "Write a unit test for function '{func}' that covers edge cases",
            "Debug why function '{func}' is throwing '{error}'",
            "Refactor the '{module}' module to improve performance",
            "Add type hints to all functions in {file}",
            "Explain what the following code does: {code_snippet}",
        ],
        "email": [
            "Extract all email addresses from the inbox and list unique senders",
            "Draft a reply to the most recent email from {person}",
            "Find all emails containing the keyword '{keyword}' from last week",
            "Summarize the key action items from emails in {folder}",
            "Send an email to {recipients} with subject '{subject}' and body '{body}'",
        ],
        "data-analysis": [
            "Calculate the average of column '{col}' grouped by '{group_col}'",
            "Create a visualization showing {metric} trends over time",
            "Identify outliers in the dataset at {path}",
            "Perform a pivot table analysis on {data_file}",
            "Calculate correlation matrix for numeric columns in {file}",
        ],
        "document-editing": [
            "Extract the first paragraph from {doc} and save to {output}",
            "Convert {doc} from Markdown to HTML format",
            "Find and highlight all mentions of '{term}' in {doc}",
            "Merge {doc1} and {doc2} into a single document",
            "Add a table of contents to {doc}",
        ],
        "memory": [
            "Recall the last conversation with {person} about {topic}",
            "Store the key insight '{insight}' associated with project '{project}'",
            "What was decided in the meeting about {topic}?",
            "List all pending tasks related to {project}",
            "Update the status of '{task}' to '{status}'",
        ],
        "communication": [
            "Analyze the sentiment of recent messages from {person}",
            "Identify action items from the chat history with {person}",
            "Summarize the conversation thread about {topic}",
            "Find the last time we discussed '{topic}'",
            "Compare communication patterns between {person1} and {person2}",
        ],
        "workflow-automation": [
            "Create a pipeline that runs '{task}' every day at {time}",
            "Notify team when {condition} is met",
            "Automate the process of {process} with approval from {approver}",
            "Schedule {task} to run after {dependent_task} completes",
            "Monitor {resource} and alert if {threshold} is exceeded",
        ],
        "system-admin": [
            "Check the CPU usage of all running processes",
            "Find processes consuming more than {threshold}% memory",
            "List all open network connections on port {port}",
            "Check disk space usage on {server}",
            "Restart the service '{service}' on {server}",
        ],
        "security": [
            "Audit access logs for {user} to find suspicious activity",
            "Check if {user} has permissions to access {resource}",
            "Review failed login attempts in the last 24 hours",
            "Verify that {password} meets password policy requirements",
            "List all files modified since {date} that contain '{secret}'",
        ],
        "web-browsing": [
            "Extract product prices from {url}",
            "Find all links to '{domain}' on {page}",
            "Scrape the latest news headlines from {site}",
            "Login to {site} with credentials and extract {data}",
            "Monitor {site} for changes to {element}",
        ],
        "multimodal": [
            "Extract text from the image at {image_path}",
            "Transcribe the audio file {audio} to text",
            "Convert the PDF {pdf} to searchable text",
            "Extract tables from {document}",
            "Generate alt-text for images in {folder}",
        ],
        "debugging": [
            "Identify why {service} is returning 500 errors",
            "Find the root cause of memory leak in {application}",
            "Debug the race condition in {code}",
            "Trace the source of unexpected {behavior}",
            "Explain the stack trace: {stack_trace}",
        ],
        "planning": [
            "Break down '{project}' into actionable tasks",
            "Estimate the effort for completing {task}",
            "Create a schedule for '{project}' with milestones",
            "Identify dependencies for task '{task}'",
            "Prioritize the following items: {items}",
        ],
    }

    # 填充变量
    FILL_VALUES = {
        "{path}": ["/data/sales.csv", "/data/users.csv", "/tmp/input.json", "/home/data/results.txt"],
        "{col}": ["Sales", "Revenue", "Quantity", "Price", "Cost", "Profit", "Discount"],
        "{dir}": ["/home/documents", "/var/logs", "/data/exports", "/tmp/uploads"],
        "{input_file}": ["data.csv", "report.xlsx", "export.json", "table.tsv"],
        "{file}": ["document.md", "config.yaml", "script.py", "data.json"],
        "{old}": ["error", "null", "undefined", "old_value"],
        "{new}": ["success", "valid", "defined", "new_value"],
        "{person}": ["John", "Sarah", "Michael", "Emily", "David"],
        "{title}": ["Weekly Standup", "Project Review", "Client Meeting", "Team Sync"],
        "{time}": ["9:00 AM", "2:30 PM", "10:00 AM", "4:00 PM"],
        "{duration}": ["30", "45", "60", "90"],
        "{people}": ["team-leads", "developers", "managers", "stakeholders"],
        "{location}": ["Room A", "Conference B", "Zoom", "Building C"],
        "{func}": ["calculate_total", "process_data", "validate_input", "merge_records"],
        "{error}": ["TypeError", "ValueError", "NullPointerException", "TimeoutError"],
        "{module}": ["auth", "payments", "notifications", "reporting"],
        "{code_snippet}": ["lambda x: x*2", "for i in range(n):", "SELECT * FROM", "async def main():"],
        "{keyword}": ["invoice", "contract", "approval", "deadline"],
        "{folder}": ["inbox", "archive", "sent", "drafts"],
        "{recipients}": ["team@company.com", "manager@company.com", "all-staff@company.com"],
        "{subject}": ["Q1 Report", "Meeting Notes", "Action Required", "Status Update"],
        "{body}": ["Please review the attached document.", "Let me know if you have questions.", "See details below."],
        "{group_col}": ["Region", "Category", "Department", "Product"],
        "{metric}": ["sales", "conversion", "engagement", "performance"],
        "{data_file}": ["/data/sales.csv", "/data/analytics.xlsx", "/data/reports.json"],
        "{doc}": ["document.md", "report.pdf", "notes.txt", "README.md"],
        "{output}": ["summary.txt", "output.md", "result.json", "export.html"],
        "{doc1}": ["part1.md", "header.md", "intro.txt"],
        "{doc2}": ["part2.md", "content.md", "conclusion.txt"],
        "{term}": ["deadline", "budget", "milestone", "deliverable"],
        "{insight}": ["users prefer mobile", "conversion drops on mobile", "price sensitivity high"],
        "{project}": ["Website Redesign", "Mobile App", "Data Migration", "Cloud Setup"],
        "{topic}": ["budget approval", "timeline", "resource allocation", "risk assessment"],
        "{task}": ["deploy to prod", "run tests", "generate report", "send notifications"],
        "{process}": ["email onboarding", "document approval", "expense reporting", "leave request"],
        "{approver}": ["manager", "director", "VP", "CEO"],
        "{dependent_task}": ["data processing", "code review", "QA testing", "security scan"],
        "{condition}": ["inventory < 100", "error rate > 5%", "response time > 2s"],
        "{resource}": ["server CPU", "database connections", "API quota", "disk space"],
        "{threshold}": ["80", "90", "95", "70"],
        "{server}": ["prod-server-1", "db-primary", "api-gateway", "web-server"],
        "{service}": ["nginx", "postgres", "redis", "elasticsearch"],
        "{user}": ["jdoe", "admin", "service_account", "guest_user"],
        "{resource}": ["/data/secure", "API keys", "customer records", "financial reports"],
        "{password}": ["Str0ng!Pass", "Admin@123", "P@ssw0rd!", "Chang3Me!"],
        "{date}": ["2024-01-01", "yesterday", "last week", "2024-06-15"],
        "{secret}": ["API_KEY", "password", "token", "credential"],
        "{url}": ["https://shop.example.com/products", "https://news.site.com", "https://prices.net/item"],
        "{page}": ["https://example.com", "https://docs.site.io", "https://blog.articles.com"],
        "{domain}": ["github.com", "api.service.com", "cdn.provider.net"],
        "{site}": ["https://news.site.com", "https://blog.example.com", "https://prices.net"],
        "{element}": ["price", "availability", "stock status", "rating"],
        "{image_path}": ["/images/photo.jpg", "/uploads/scan.png", "/docs/screenshot.png"],
        "{audio}": ["/recordings/meeting.mp3", "/voicemail/message.wav", "/podcast/episode.mp3"],
        "{pdf}": ["/documents/report.pdf", "/contracts/agreement.pdf", "/invoices/bill.pdf"],
        "{application}": ["web-server", "database", "cache", "queue"],
        "{behavior}": ["slow response", "high latency", "connection drops", "data loss"],
        "{stack_trace}": ["Traceback (most recent call last):", "at java.base/java.io:", "in node_modules/"],
        "{items}": ["task A, task B, task C", "feature 1, feature 2, feature 3", "bug fix, improvement, refactor"],
    }

    def __init__(self, tasks_per_domain: int = 10, seed: int = 42):
        self.tasks_per_domain = tasks_per_domain
        self.seed = seed
        random.seed(seed)

    def generate(self) -> List[Dict]:
        """生成所有领域的任务"""
        tasks = []
        task_id = 1

        for domain in AWESOME_SKILL_DOMAINS:
            domain_tasks = self._generate_domain_tasks(domain, task_id)
            tasks.extend(domain_tasks)
            task_id += len(domain_tasks)

        return tasks

    def _generate_domain_tasks(self, domain: str, start_id: int) -> List[Dict]:
        """生成单个领域的任务"""
        templates = self.TASK_TEMPLATES.get(domain, [])
        if not templates:
            templates = ["Complete the {domain} task: {instruction}"]

        tasks = []
        for i in range(self.tasks_per_domain):
            template = templates[i % len(templates)]
            instruction = self._fill_template(template)

            task = {
                "id": f"{domain}_{start_id + i}",
                "domain": domain,
                "instruction": instruction,
                "expected_pattern": self._get_expected_pattern(domain)
            }
            tasks.append(task)

        return tasks

    def _fill_template(self, template: str) -> str:
        """填充模板变量"""
        result = template
        for placeholder, values in self.FILL_VALUES.items():
            if placeholder in result:
                result = result.replace(placeholder, random.choice(values))
        return result

    def _get_expected_pattern(self, domain: str) -> str:
        """获取领域的成功模式"""
        patterns = {
            "file-operations": "file_read, data_processing, file_write",
            "calendar": "schedule_query, meeting_create, conflict_check",
            "code-assistance": "code_analysis, test_write, debug_trace",
            "email": "email_parse, email_send, search_filter",
            "data-analysis": "data_load, aggregation, visualization",
            "document-editing": "doc_parse, format_convert, content_extract",
            "memory": "context_retrieve, fact_store, query",
            "communication": "message_parse, sentiment_analyze, action_extract",
            "workflow-automation": "trigger_setup, condition_check, notification_send",
            "system-admin": "process_list, resource_check, service_restart",
            "security": "log_audit, permission_check, access_verify",
            "web-browsing": "page_fetch, element_extract, data_scrape",
            "multimodal": "image_parse, audio_transcribe, pdf_extract",
            "debugging": "error_trace, root_cause, fix_suggest",
            "planning": "task_breakdown, dependency_graph, schedule_create",
        }
        return patterns.get(domain, "general_processing")

    def get_tasks_by_domain(self, tasks: List[Dict], domain: str) -> List[Dict]:
        """按领域筛选任务"""
        return [t for t in tasks if t.get("domain") == domain]

    def save(self, tasks: List[Dict], path: str):
        """保存任务集到文件"""
        with open(path, 'w', encoding='utf-8') as f:
            json.dump({
                "num_tasks": len(tasks),
                "domains": AWESOME_SKILL_DOMAINS,
                "tasks": tasks
            }, f, indent=2, ensure_ascii=False)

    @classmethod
    def load(cls, path: str) -> List[Dict]:
        """从文件加载任务集"""
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return data.get("tasks", [])


if __name__ == "__main__":
    # 生成 benchmark
    benchmark = MultiDomainBenchmark(tasks_per_domain=10, seed=42)
    tasks = benchmark.generate()

    print(f"Generated {len(tasks)} tasks across {len(AWESOME_SKILL_DOMAINS)} domains")

    # 统计
    domain_counts = {}
    for t in tasks:
        d = t["domain"]
        domain_counts[d] = domain_counts.get(d, 0) + 1

    for domain, count in sorted(domain_counts.items()):
        print(f"  {domain}: {count}")

    # 保存
    import os
    os.makedirs("assets/input", exist_ok=True)
    benchmark.save(tasks, "assets/input/multidomain_benchmark.json")

    print("\nSample tasks:")
    for i in range(5):
        print(f"  [{tasks[i]['id']}] {tasks[i]['domain']}: {tasks[i]['instruction'][:60]}...")
