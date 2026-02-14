#!/usr/bin/env python3
"""
Follow-up Script for Six Hats Brainstorming
============================================
Load a previous session and continue with follow-up questions.

Usage:
    python Code/follow.py                    # Load most recent session
    python Code/follow.py output/session.json   # Load specific session
"""

import sys
import datetime
from pathlib import Path

# Add Code directory to path for imports
sys.path.insert(0, str(Path(__file__).parent))

from sixhats_brainstorm import SixHatsBrainstorming


def main():
    """Main entry point for follow-up sessions."""
    print("\n" + "═" * 60)
    print("🔄 SIX HATS FOLLOW-UP SESSION")
    print("═" * 60)
    
    # Initialize system
    system = SixHatsBrainstorming(
        reference_dir="reference",
        experts_file="experts/experts.md"
    )
    
    # Determine which session to load
    if len(sys.argv) > 1:
        session_path = sys.argv[1]
    else:
        session_path = system.find_latest_session()
        if not session_path:
            print("❌ No previous session found in output/")
            print("   Run 'python Code/sixhats_brainstorm.py' first to create a session.")
            return
    
    # Load session
    print(f"\n📂 Loading session: {session_path}")
    if not system.load_session_json(session_path):
        return
    
    # Show session summary
    print("\n" + "-" * 60)
    print(f"📌 Topic: {system.session.topic}")
    print(f"📅 Date: {system.session.timestamp}")
    print(f"👥 Experts: {', '.join(e.name for e in system.session.experts)}")
    print(f"💬 Previous follow-ups: {len(system.session.followup_rounds)}")
    print("-" * 60)
    
    # Show synthesis summary
    print("\n📋 SYNTHESIS (from previous session):")
    print("-" * 40)
    # Show first 800 chars of synthesis
    synthesis_preview = system.session.synthesis[:800]
    if len(system.session.synthesis) > 800:
        synthesis_preview += "\n... (truncated, see full report)"
    print(synthesis_preview)
    print("-" * 40)
    
    # Show previous follow-up questions if any
    if system.session.followup_rounds:
        print("\n📝 Previous follow-up questions:")
        for i, fu in enumerate(system.session.followup_rounds, 1):
            print(f"   {i}. {fu['question'][:60]}...")
    
    # Start follow-up loop
    print("\n" + "═" * 60)
    print("📌 CONTINUE FOLLOW-UP QUESTIONS")
    print("═" * 60)
    print("")
    print("💡 Tips:")
    print("   • Ask any question → all experts respond")
    print("   • @Elena what about X? → only Elena responds")
    print("   • @Alex @Maya compare your views → only Alex and Maya respond")
    print("")
    print("Commands:")
    print("   • 'done' - Generate new final report and save")
    print("   • 'save' - Save progress without new report")
    print("   • 'quit' - Exit without saving")
    print("")
    
    questions_added = 0
    
    while True:
        question = input("❓ Your question: ").strip()
        
        if question.lower() == 'quit':
            print("\n👋 Exiting without saving new questions.")
            return
        
        if question.lower() == 'save':
            # Save session state
            json_path = system.save_session_json()
            print(f"✅ Session saved: {json_path}")
            continue
        
        if question.lower() in ['done', '']:
            if questions_added == 0:
                print("\n⚠️  No new questions asked. Exiting.")
                return
            break
        
        # Run follow-up round
        system.run_followup_round(question)
        questions_added += 1
        print("-" * 40)
    
    # Generate new final report incorporating all follow-ups
    print("\n📝 Generating updated final report...")
    system.session.final_report = system.generate_final_report(system.session.topic)
    
    # Update timestamp for new version
    old_timestamp = system.session.timestamp
    new_timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    system.session.timestamp = new_timestamp
    print(f"📌 New version: {old_timestamp} → {new_timestamp}")
    
    # Save updated session with new timestamp
    json_path = system.save_session_json()
    print(f"💾 Session saved: {json_path}")
    
    # Export options
    print("\n📄 Export updated report?")
    print("   1. Markdown (.md)")
    print("   2. Word (.docx)")
    print("   3. Both")
    print("   4. Skip")
    export_choice = input("\nChoice (1/2/3/4): ").strip()
    
    if export_choice == "1":
        filepath = system.export_md()
        print(f"✅ Report exported: {filepath}")
    elif export_choice == "2":
        filepath = system.export_docx()
        print(f"✅ Report exported: {filepath}")
    elif export_choice == "3":
        md_path = system.export_md()
        docx_path = system.export_docx()
        print(f"✅ Reports exported:\n   - {md_path}\n   - {docx_path}")
    
    print(f"\n👋 Follow-up session complete!")
    print(f"   Total follow-up rounds: {len(system.session.followup_rounds)}")


if __name__ == "__main__":
    main()
