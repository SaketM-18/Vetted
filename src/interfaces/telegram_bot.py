import html
import logging
from src.config import settings
from src.trust.verifier_agent import verify_company_and_listing
from src.agent.core import career_agent

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def _format_verification_for_telegram(report) -> str:
    """Formats verification report using safe HTML (never crashes on underscores in URLs)."""
    verdict = html.escape(report.verdict.replace("_", " ").upper())
    company = html.escape(report.company_name)
    lines = [
        f"<b>Due-Diligence Report: {company}</b>",
        f"Verdict: <code>{verdict}</code>",
        f"• Official ATS: <code>{html.escape(report.ats_status)}</code>",
        f"• GitHub Org: <code>{html.escape(report.github_status)}</code>",
        f"• Website: <code>{html.escape(report.website_status)}</code>",
        "",
        html.escape(report.summary),
    ]
    if report.red_flags:
        lines.append("\n<b>Red Flags:</b>")
        for rf in report.red_flags:
            lines.append(
                f"• [{html.escape(rf.category)}] \"{html.escape(rf.quote)}\" — {html.escape(rf.explanation)}"
            )
    if report.citations:
        lines.append("\n<b>Verified Citations:</b>")
        for c in report.citations[:3]:
            src = html.escape(c.source_url or "listing")
            lines.append(f"• {html.escape(c.source_type)}: {src}")
    if report.unverified_claims:
        lines.append("\n<b>Couldn't Verify:</b>")
        for u in report.unverified_claims:
            lines.append(f"• {html.escape(u)}")
    return "\n".join(lines)


def start_telegram_bot():
    """Runs the Telegram Bot connected to the Live RAG Verification & Search backend."""
    token = settings.TELEGRAM_BOT_TOKEN
    if not token or token.strip() in {"", "your_telegram_bot_token_here"}:
        print("\n" + "=" * 70)
        print("TELEGRAM BOT SETUP:")
        print("1. Create a bot with @BotFather on Telegram.")
        print("2. Set TELEGRAM_BOT_TOKEN=your_token in .env")
        print("3. Run: python -m src.interfaces.telegram_bot")
        print("=" * 70 + "\n")
        return

    try:
        from telegram import Update
        from telegram.ext import ApplicationBuilder, CommandHandler, MessageHandler, ContextTypes, filters
    except ImportError:
        print("python-telegram-bot is not installed. Run: pip install python-telegram-bot")
        return

    async def handle_start(update: Update, context: ContextTypes.DEFAULT_TYPE):
        user_name = html.escape(update.effective_user.first_name if update.effective_user else "there")
        welcome_msg = (
            f"Hi {user_name}! I'm <b>Vetted</b>.\n\n"
            "Forward any WhatsApp/Telegram internship message or paste a company + role here. "
            "I will check:\n"
            "• Live website &amp; DNS authenticity\n"
            "• Official Greenhouse / Lever / Ashby ATS boards\n"
            "• Public GitHub engineering activity\n"
            "• Hidden deposit, probation, or bond traps\n\n"
            "Or use <code>/verify &lt;text&gt;</code> anytime."
        )
        await update.message.reply_text(welcome_msg, parse_mode="HTML")

    async def handle_verify_cmd(update: Update, context: ContextTypes.DEFAULT_TYPE):
        text = " ".join(context.args) if context.args else ""
        if not text:
            await update.message.reply_text(
                "Usage: <code>/verify &lt;paste job message or company name&gt;</code>",
                parse_mode="HTML",
            )
            return
        user_id = str(update.effective_user.id) if update.effective_user else "tg-user"
        await context.bot.send_chat_action(chat_id=update.effective_chat.id, action="typing")
        report = verify_company_and_listing(raw_input=text, session_id=f"tg_{user_id}", live_lookup=True)
        await update.message.reply_text(_format_verification_for_telegram(report), parse_mode="HTML")

    async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
        user_text = update.message.text or ""
        user_id = str(update.effective_user.id) if update.effective_user else "tg-user"
        session_id = f"tg_{user_id}"

        await context.bot.send_chat_action(chat_id=update.effective_chat.id, action="typing")

        if len(user_text.splitlines()) >= 2 or any(
            kw in user_text.lower() for kw in ["stipend", "hiring", "deposit", "verify", "@", "apply", "intern"]
        ):
            report = verify_company_and_listing(raw_input=user_text, session_id=session_id, live_lookup=True)
            await update.message.reply_text(_format_verification_for_telegram(report), parse_mode="HTML")
        else:
            response = career_agent.chat(session_id=session_id, message=user_text)
            if response.referenced_jobs:
                lines = [f"<b>Found {len(response.referenced_jobs)} matching roles:</b>\n"]
                for idx, j in enumerate(response.referenced_jobs, 1):
                    stipend = (
                        f"₹{j.min_stipend:,}/mo" if j.max_stipend > 0 and j.min_stipend == j.max_stipend
                        else (f"₹{j.min_stipend:,}–₹{j.max_stipend:,}/mo" if j.max_stipend > 0 else "Not disclosed")
                    )
                    skills_str = ", ".join(j.skills[:4]) if j.skills else "General"
                    apply_part = f' · <a href="{html.escape(j.application_url)}">Apply</a>' if j.application_url else ""
                    reason_line = f"• Why: {html.escape(j.match_reason)}\n" if j.match_reason else ""
                    lines.append(
                        f"<b>{idx}. {html.escape(j.title)}</b> at <b>{html.escape(j.company_name)}</b>\n"
                        f"• {html.escape(j.location)} ({html.escape(j.work_mode)}) · {html.escape(stipend)}\n"
                        f"{reason_line}"
                        f"• Skills: {html.escape(skills_str)}{apply_part}\n"
                        f"• ID: <code>{html.escape(j.id)}</code>\n"
                    )
                await update.message.reply_text("\n".join(lines), parse_mode="HTML", disable_web_page_preview=True)
            else:
                await update.message.reply_text(html.escape(response.reply), parse_mode="HTML")

    print("Starting Vetted Telegram Bot polling...")
    app = ApplicationBuilder().token(token.strip()).build()
    app.add_handler(CommandHandler("start", handle_start))
    app.add_handler(CommandHandler("verify", handle_verify_cmd))
    app.add_handler(MessageHandler(filters.TEXT & (~filters.COMMAND), handle_message))
    app.run_polling()


if __name__ == "__main__":
    start_telegram_bot()
