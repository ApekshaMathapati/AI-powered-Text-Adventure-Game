import json
import re
import numpy as np
import faiss
from ctransformers import AutoModelForCausalLM
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Any, Tuple

# ============================
# Config & Constants
# ============================
NPC_RANDOM_INTERACTION_PROB = 0.10   # baseline chance an NPC may chime in
NPC_COOLDOWN_TURNS = 2               # min turns between an NPC's actions
NPC_MAX_RESPONSES_PER_TURN = 4       # global cap per turn
NPC_MAX_RESPONSES_PER_NPC = 1        # per-NPC cap per turn

MAX_LAST_GAME_CHARS = 700            # keep recent scene compact
MAX_NPC_ROSTER = 4                   # number of NPC summaries to show the story LLM
LORE_K = 2                           # how many lore facts to retrieve
MAX_NEW_TOKENS_STORY = 160           # story continuation length
MAX_NEW_TOKENS_NPC = 80              # NPC utterance length
LLM_TEMPERATURE_STORY = 0.8
LLM_TEMPERATURE_NPC = 0.7

# ============================
# Utility helpers
# ============================
def _truncate_tail(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return "…" + text[-max_chars:]


def _select_relevant_npcs(prompt: str, last_game: str, npcs: List[Dict[str, Any]], max_n: int) -> List[Dict[str, Any]]:
    prompt_l = prompt.lower()
    last_l = last_game.lower()
    scored = []
    for npc in npcs:
        name = npc["name"]
        goal = npc["goal"]
        first = name.split()[0].lower()
        score = 0
        if first in prompt_l or name.lower() in prompt_l:
            score += 3
        if first in last_l or name.lower() in last_l:
            score += 2
        for w in goal.lower().split():
            if len(w) >= 5 and (w in prompt_l or w in last_l):
                score += 1
        scored.append((score, npc))
    scored = [p for p in scored if p[0] > 0]
    scored.sort(key=lambda x: x[0], reverse=True)
    return [npc for _, npc in scored[:max_n]]


def build_npc_roster_context(npcs: List[Dict[str, Any]], prompt: str, last_game: str) -> str:
    selected = _select_relevant_npcs(prompt, last_game, npcs, MAX_NPC_ROSTER)
    if not selected:
        return ""
    lines = []
    for npc in selected:
        lines.append(f"- {npc['name']} | goal: {npc['goal']} | personality: {npc['personality']}")
    header = (
        "NPCs (optional; include only if relevant):\n"
    )
    return header + "\n".join(lines) + "\n\n"


# ============================
# Lore / RAG
# ============================
initial_lore = [
    "The kingdom of Eldoria is ruled by a wise queen.",
    "Magic is forbidden in the northern lands.",
    "The enchanted forest is home to mystical creatures.",
    "A legendary sword is hidden in the ancient ruins.",
    "Villagers fear the haunted cave near the mountains.",
    "Potions can heal wounds or grant temporary powers.",
    "The royal castle is protected by enchanted guards.",
    "A secret passage connects the castle to the village.",
    "The dragon's lair is filled with gold and danger.",
    "Only those with the amulet can enter the hidden temple."
]

embedder = SentenceTransformer('all-MiniLM-L6-v2')
lore: List[str] = list(initial_lore)
lore_embeddings = embedder.encode(lore).astype('float32')
faiss_index = faiss.IndexFlatL2(lore_embeddings.shape[1])
faiss_index.add(lore_embeddings)
embedding_cache: Dict[str, np.ndarray] = {}


def cached_embed(text: str) -> np.ndarray:
    if text not in embedding_cache:
        embedding_cache[text] = embedder.encode([text])[0].astype('float32')
    return embedding_cache[text]


def retrieve_lore(query: str, k: int = LORE_K) -> List[str]:
    if not lore:
        return []
    query_emb = np.array([cached_embed(query)])
    D, I = faiss_index.search(query_emb, min(k, len(lore)))
    return [lore[i] for i in I[0]]


def add_new_lore(new_fact: str) -> None:
    if not new_fact:
        return
    lore.append(new_fact)
    new_emb = embedder.encode([new_fact]).astype('float32')
    faiss_index.add(new_emb)


# ============================
# Inventory helpers (fixed)
# ============================
INVENTORY_ADD_PAT = re.compile(
    r"\b(?:You|Player)\s+(?:pick(?:ed)?\s*up|take|took|grab|collect|acquire|acquired|obtain|obtained|get|got|receive|received|carry|carried)\s+(?:a|an|the)?\s*([\w\s]+?)(?=\s+(?:from|with|and|,|\.|$))",
    flags=re.IGNORECASE,
)

INVENTORY_REM_PAT = re.compile(
    r"\b(?:You|Player)\s+(?:use|used|drop|dropped|lose|lost|discard|discarded|spent|consume|consumed|remove|removed)\s+(?:a|an|the)?\s*([\w\s]+?)(?=\s+(?:with|and|,|\.|$))",
    flags=re.IGNORECASE,
)


def _informative_sentences(text: str) -> List[str]:
    """Split story into usable sentences (ignore menus/options)."""
    parts = re.split(r'(?<=[\.!])\s+', text)
    filtered = []
    for s in parts:
        sl = s.strip()
        if not sl:
            continue
        if '?' in sl:
            continue
        if sl.startswith(("A)", "B)", "C)", "D)")):
            continue
        # Removed "Inventory:" from the skip list so we can parse those too
        if any(key in sl for key in ["Do you want", "Options:", "New task:", "Choice:", "Select:"]):
            continue
        filtered.append(sl)
    return filtered


def normalize_item(item: str) -> str:
    """Lowercase and strip punctuation for consistent inventory keys."""
    return re.sub(r'[^a-z0-9\s]', '', item.lower()).strip()


def update_inventory(story: str, inventory: List[str]) -> Tuple[List[str], List[str], List[str]]:
    additions: List[str] = []
    removals: List[str] = []

    for sentence in _informative_sentences(story):
        additions.extend(INVENTORY_ADD_PAT.findall(sentence))
        removals.extend(INVENTORY_REM_PAT.findall(sentence))

    additions = [normalize_item(i) for i in additions if i.strip()]
    removals = [normalize_item(i) for i in removals if i.strip()]

    for item in additions:
        if item and item not in inventory:
            inventory.append(item)

    for item in removals:
        if item in inventory:
            inventory.remove(item)

    return inventory, additions, removals

# ============================
# LLM setup (shared across story + NPCs)
# ============================
model = AutoModelForCausalLM.from_pretrained(
    "TheBloke/Llama-2-7B-Chat-GGUF",
    model_file="llama-2-7b-chat.Q4_K_M.gguf",
    model_type="llama",
)


# ============================
# Agentic NPCs
# ============================
class NPCAgent:
    """An autonomous NPC with its own memory and decision policy."""

    def __init__(self, name: str, goal: str, personality: str):
        self.name = name
        self.goal = goal
        self.personality = personality
        self.memory: List[Dict[str, Any]] = []
        self.last_acted_turn: int = -999
        self.turn_acts_remaining: int = NPC_MAX_RESPONSES_PER_NPC

    def reset_turn_budget(self):
        self.turn_acts_remaining = NPC_MAX_RESPONSES_PER_NPC

    def remember(self, event: str, turn: int, who: str = "world"):
        self.memory.append({"who": who, "event": event, "turn": turn})
        # keep memory lean
        if len(self.memory) > 200:
            self.memory = self.memory[-200:]

    def salience(self, player_action: str, story: str) -> float:
        """Heuristic salience score to guide decision to act."""
        score = 0.0
        first = self.name.split()[0].lower()
        full = self.name.lower()
        text = (player_action + "\n" + story).lower()
        # Name mention boosts
        if first in text or full in text:
            score += 1.5
        # Goal keywords overlap (rough)
        for w in set(self.goal.lower().split()):
            if len(w) >= 5 and w in text:
                score += 0.3
        # Personality hooks
        if any(k in text for k in ["steal", "forge", "oracle", "vision", "forest", "undead", "merchant", "healer", "guard", "assassin"]):
            score += 0.2
        # Recent memory echo
        if self.memory and any(self.name.lower() in (m.get("event", "").lower()) for m in self.memory[-3:]):
            score += 0.1
        return score

    def decide_to_act(self, player_action: str, story: str, turn: int) -> bool:
        if turn - self.last_acted_turn < NPC_COOLDOWN_TURNS:
            return False
        if self.turn_acts_remaining <= 0:
            return False
        # Combine salience + randomness
        s = self.salience(player_action, story)
        base = NPC_RANDOM_INTERACTION_PROB
        prob = min(0.9, base + 0.15 * s)
        return np.random.rand() < prob

    def speak(self, recent_context: str, inventory: List[str], retrieved_lore: List[str], other_npc_lines: List[str], turn: int) -> str:
        mem_snippets = "\n".join([f"- T{m['turn']}: {m['who']} said/did: {m['event']}" for m in self.memory[-5:]]) or "- (no prior memory)"
        lore_str = "\n".join(f"- {f}" for f in retrieved_lore) if retrieved_lore else "- (none)"
        others = "\n".join(other_npc_lines[-3:]) if other_npc_lines else "(none)"

        prompt = (
            f"System: You are {self.name}, {self.personality}.\n"
            f"Your standing goal: {self.goal}. Stay in character; be concise (1-3 sentences).\n"
            f"Avoid duplicating narration; add value with plans, warnings, questions, or offers.\n"
            f"If offering help, make it actionable.\n\n"
            f"Recent scene:\n{recent_context}\n\n"
            f"Party inventory: {', '.join(inventory) if inventory else 'Empty'}\n"
            f"Relevant lore:\n{lore_str}\n\n"
            f"Your recent memory:\n{mem_snippets}\n\n"
            f"Other NPCs this turn:\n{others}\n\n"
            f"Now speak as {self.name}:"
        )
        out = model(prompt, max_new_tokens=MAX_NEW_TOKENS_NPC, temperature=LLM_TEMPERATURE_NPC)
        text = str(out).strip()
        self.last_acted_turn = turn
        self.turn_acts_remaining -= 1
        # store memory of own speech
        self.remember(event=text, turn=turn, who=self.name)
        return f"{self.name}: {text}"


# ============================
# NPC roster construction
# ============================
npc_seed = [
    {"name": "Mira the thief", "goal": "Steal the amulet from the player", "personality": "sneaky but charming"},
    {"name": "Tharnak the blacksmith", "goal": "Forge a legendary weapon", "personality": "gruff but kind"},
    {"name": "Elysia the oracle", "goal": "Guide the player with cryptic visions", "personality": "mysterious and wise"},
    {"name": "Kael the ranger", "goal": "Protect the forest from invaders", "personality": "calm and vigilant"},
    {"name": "Vox the necromancer", "goal": "Raise an undead army", "personality": "cold and calculating"},
    {"name": "Lira the merchant", "goal": "Sell rare magical artifacts", "personality": "greedy but fair"},
    {"name": "Drake the bounty hunter", "goal": "Capture a fugitive hiding in the kingdom", "personality": "ruthless and direct"},
    {"name": "Selene the healer", "goal": "Cure a spreading plague", "personality": "gentle and determined"},
    {"name": "Gorim the guard captain", "goal": "Keep order in the capital city", "personality": "loyal and strict"},
    {"name": "Zara the assassin", "goal": "Eliminate a royal target", "personality": "silent and precise"},
]

npc_agents: List[NPCAgent] = [NPCAgent(**cfg) for cfg in npc_seed]


# ============================
# Story generation
# ============================
def generate_story(prompt: str, history: List[str], inventory: List[str]) -> str:
    system_prompt = (
        "You are a text adventure engine. "
        "Continue only from the latest player action. "
        "Give clear tasks. If items are picked/used, state it plainly. "
        "Keep it concise and engaging.\n"
    )
    retrieved = retrieve_lore(prompt, k=LORE_K)
    lore_str = "\n".join(f"- {fact}" for fact in retrieved)
    lore_context = f"Relevant Lore:\n{lore_str}\n\n" if lore_str else ""
    inventory_str = f"Inventory: {', '.join(inventory) if inventory else 'Empty'}\n"
    last_game = next((h for h in reversed(history) if h.startswith("Game:")), "Game: The adventure begins...")
    last_game_text = last_game.split("Game:", 1)[-1].strip()
    last_game_text = _truncate_tail(last_game_text, MAX_LAST_GAME_CHARS)

    # Small NPC roster context so the story LLM can optionally weave them in
    npc_context = build_npc_roster_context([vars(n) for n in npc_agents], prompt, last_game_text)

    full_prompt = (
        f"{system_prompt}"
        f"{lore_context}"
        f"{npc_context}"
        f"{inventory_str}"
        f"Game: {last_game_text}\n"
        f"Player action: {prompt}\n"
        f"Game:"
    )
    output = model(full_prompt, max_new_tokens=MAX_NEW_TOKENS_STORY, temperature=LLM_TEMPERATURE_STORY)
    return str(output).strip()


# ============================
# NPC memory updater (appearance detection)
# ============================
def update_npc_memory_from_story(story: str, current_turn: int) -> None:
    text = story.lower()
    for npc in npc_agents:
        first = npc.name.split()[0].lower()
        full = npc.name.lower()
        if first in text or full in text:
            npc.remember(event="appeared in scene", turn=current_turn, who="Game")


# ============================
# Turn-level NPC orchestration
# ============================
def run_npc_turn(user_input: str, story: str, inventory: List[str], turn: int) -> List[str]:
    """Give each NPC a chance to act. Supports limited cross-talk in a single pass."""
    # Reset per-turn budgets
    for npc in npc_agents:
        npc.reset_turn_budget()

    lines: List[str] = []
    # First pass: decide who speaks
    candidates: List[NPCAgent] = []
    for npc in npc_agents:
        if len(lines) >= NPC_MAX_RESPONSES_PER_TURN:
            break
        if npc.decide_to_act(user_input, story, turn):
            candidates.append(npc)

    # Second pass: speaking (with awareness of other lines)
    retrieved = retrieve_lore(user_input + "\n" + story, k=LORE_K)
    recent_context = f"Prev: {story}\nPlayer: {user_input}"[:1000]

    for npc in candidates:
        if len(lines) >= NPC_MAX_RESPONSES_PER_TURN:
            break
        try:
            spoken = npc.speak(
                recent_context=recent_context,
                inventory=inventory,
                retrieved_lore=retrieved,
                other_npc_lines=lines,
                turn=turn,
            )
            lines.append(spoken)
        except Exception as e:
            lines.append(f"{npc.name}: (falls silent) [{e}]")

    return lines


# ============================
# Main game loop
# ============================
def main():
    print("Welcome to the Agentic NPC Text Adventure!")
    theme = input("Enter a theme for your adventure: ")
    intro_prompt = f"Begin an adventure based on the theme: {theme}"
    inventory: List[str] = []
    history: List[str] = [f"Theme: {theme}"]

    intro_story = generate_story(intro_prompt, [], inventory)
    history.append(f"Game: {intro_story}")
    print("\nGame: " + intro_story)

    turn = 0
    while True:
        user_input = input("Your action: ").strip()
        if user_input.lower() in ["quit", "exit"]:
            print("Thanks for playing!")
            break
        if not user_input:
            print("Please enter an action.")
            continue

        turn += 1
        story = generate_story(user_input, history, inventory)
        inventory, added, removed = update_inventory(story, inventory)
        history.append(f"Player: {user_input}")
        history.append(f"Game: {story}")

        print("\nGame: " + story)

        # Update NPC memories for appearances in story
        update_npc_memory_from_story(story, turn)
        for npc in npc_agents:
            npc.remember(event=f"Player action: {user_input}", turn=turn, who="Player")

        # NPC autonomous phase
        npc_lines = run_npc_turn(user_input, story, inventory, turn)
        if npc_lines:
            print("\n--- NPC Interactions ---")
            for line in npc_lines:
                print(line)

        # Inventory readout
        delta = []
        if added:
            delta.append("+" + ", ".join(added))
        if removed:
            delta.append("-" + ", ".join(removed))
        delta_str = f" [{' | '.join(delta)}]" if delta else ""
        print(f"\n[Inventory: {', '.join(inventory) if inventory else 'Empty'}]{delta_str}")

    # Save session
    with open("adventure_log.json", "w", encoding="utf-8") as f:
        json.dump({
            "history": history,
            "inventory": inventory,
            "npcs": [
                {
                    "name": n.name,
                    "goal": n.goal,
                    "personality": n.personality,
                    "memory": n.memory,
                    "last_acted_turn": n.last_acted_turn,
                }
                for n in npc_agents
            ],
            "lore": lore,
        }, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
