# The README demo: session 1 states a rule, session 2 (a new process) follows it
# from memory, then a dream and the memory file it left behind.
#
# Record from the repository root:   vhs docs/demo.tape   (writes docs/demo.gif)
#
# Needs: VHS (https://github.com/charmbracelet/vhs, with ttyd and ffmpeg), the
# quickstart done (database up, `remfold init`), and a hosted chat model in .env,
# so the GIF doesn't show minutes of CPU time. The README's "Without a GPU"
# section has the three lines. Each recording uses a new namespace
# (demo-<timestamp>), so it always starts from empty memory.

Output docs/demo.gif

Require uv

Set Shell "bash"
Set FontSize 16
Set Width 1280
Set Height 720
Set Padding 24
Set TypingSpeed 35ms
Set Theme "Catppuccin Mocha"
Set WindowBar Colorful

# Setup, not shown: a short prompt, a fresh namespace and a short alias.
Hide
Type "export PS1='> ' REMFOLD_NAMESPACE=demo-$(date +%s)" Enter
Type "alias agent='uv run python examples/openai_agents_agent.py'" Enter
Type "uv run remfold init > /dev/null && clear" Enter
Wait@60s />\s*$/
Show

Type "# Session 1: tell the agent a rule." Enter
Sleep 600ms
Type 'agent "Never write scripts in /tmp; use ./scratch. Remember that."'
Sleep 400ms
Enter
Wait@90s />\s*$/
Sleep 2.5s

Type "# Session 2: a new process. It only has memory to go on." Enter
Sleep 600ms
Type 'agent "Write a log cleanup script. Where will you save it?"'
Sleep 400ms
Enter
Wait@90s />\s*$/
Sleep 3s

Type "clear" Enter
Type "# Dreaming folds the sessions into the memory files." Enter
Sleep 600ms
Type "uv run remfold dream" Enter
Wait@180s />\s*$/
Sleep 1.5s
Type "uv run remfold inspect preferences/coding.md" Enter
Wait@60s />\s*$/
Sleep 5s
