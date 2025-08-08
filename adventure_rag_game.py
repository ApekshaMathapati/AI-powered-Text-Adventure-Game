import json
import re
import numpy as np
import faiss
from ctransformers import AutoModelForCausalLM
from sentence_transformers import SentenceTransformer

# --- Agentic NPC Definitions ---
npc_agents = [
    {"name": "Mira the thief", "goal": "Steal the amulet from the player", "personality": "sneaky but charming", "memory": []},
    {"name": "Tharnak the blacksmith", "goal": "Forge a legendary weapon", "personality": "gruff but kind", "memory": []},
    {"name": "Elysia the oracle", "goal": "Guide the player with cryptic visions", "personality": "mysterious and wise", "memory": []},
    {"name": "Kael the ranger", "goal": "Protect the forest from invaders", "personality": "calm and vigilant", "memory": []},
    {"name": "Vox the necromancer", "goal": "Raise an undead army", "personality": "cold and calculating", "memory": []},
    {"name": "Lira the merchant", "goal": "Sell rare magical artifacts", "personality": "greedy but fair", "memory": []},
    {"name": "Drake the bounty hunter", "goal": "Capture a fugitive hiding in the kingdom", "personality": "ruthless and direct", "memory": []},
    {"name": "Selene the healer", "goal": "Cure a spreading plague", "personality": "gentle and determined", "memory": []},
    {"name": "Gorim the guard captain", "goal": "Keep order in the capital city", "personality": "loyal and strict", "memory": []},
    {"name": "Zara the assassin", "goal": "Eliminate a royal target", "personality": "silent and precise", "memory": []}
]

# Controls for NPC interaction frequency
NPC_RANDOM_INTERACTION_PROB = 0.05  # Set to 0.0 to disable random NPC chatter entirely
NPC_COOLDOWN_TURNS = 3              # Minimum turns between an NPC's responses
NPC_MAX_RESPONSES_PER_TURN = 2      # Cap total NPC messages per turn

# --- NPC Action/Response Logic ---
def npc_act_and_respond(npcs, player_action, story, current_turn):
    responses = []
    for npc in npcs:
        if len(responses) >= NPC_MAX_RESPONSES_PER_TURN:
            break

        # Cooldown check
        last_turn = npc.get("last_acted_turn", -999)
        if current_turn - last_turn < NPC_COOLDOWN_TURNS:
            continue

        # Trigger rules: explicit mention by name (in action or story), else low random chance
        first_name = npc["name"].split()[0].lower()
        name_in_action = first_name in player_action.lower()
        name_in_story = first_name in story.lower()
        random_trigger = np.random.rand() < NPC_RANDOM_INTERACTION_PROB

        act = name_in_action or name_in_story or random_trigger
        if not act:
            continue

        # Generate a simple response based on personality and goal
        response = f"{npc['name']} ({npc['personality']}): "
        if "sneaky" in npc["personality"]:
            response += f"*whispers* I'm keeping an eye out for opportunities to {npc['goal'].lower()}."
        elif "gruff" in npc["personality"]:
            response += f"*grunts* Still working on my goal: {npc['goal'].lower()}."
        elif "mysterious" in npc["personality"]:
            response += f"*cryptically* The path to {npc['goal'].lower()} is not always clear."
        elif "calm" in npc["personality"]:
            response += f"*softly* I remain vigilant in my quest to {npc['goal'].lower()}."
        elif "cold" in npc["personality"]:
            response += f"*coldly* My plans to {npc['goal'].lower()} continue."
        elif "greedy" in npc["personality"]:
            response += f"*counts coins* I wonder if I can {npc['goal'].lower()} soon."
        elif "ruthless" in npc["personality"]:
            response += f"*directly* I won't stop until I {npc['goal'].lower()}."
        elif "gentle" in npc["personality"]:
            response += f"*gently* I hope to {npc['goal'].lower()} for everyone."
        elif "loyal" in npc["personality"]:
            response += f"*firmly* My duty is to {npc['goal'].lower()}."
        elif "silent" in npc["personality"]:
            response += f"*quietly* My mission to {npc['goal'].lower()} is underway."
        else:
            response += f"I am focused on my goal: {npc['goal'].lower()}."

        responses.append(response)

        # Update memory and cooldown
        npc.setdefault("memory", []).append({
            "event": f"Player did: {player_action}",
            "story": story,
            "turn": current_turn,
        })
        npc["last_acted_turn"] = current_turn

    return responses

# --- 1. Load Llama 2 Model (quantized, 7B Chat) ---
model = AutoModelForCausalLM.from_pretrained(
    "TheBloke/Llama-2-7B-Chat-GGUF",
    model_file="llama-2-7b-chat.Q4_K_M.gguf",
    model_type="llama"
)

# --- 2. Setup RAG: Lore/World Knowledge Base ---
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
lore = list(initial_lore)
lore_embeddings = embedder.encode(lore).astype('float32')
faiss_index = faiss.IndexFlatL2(lore_embeddings.shape[1])
faiss_index.add(lore_embeddings)
embedding_cache = {}

def cached_embed(text):
    if text not in embedding_cache:
        embedding_cache[text] = embedder.encode([text])[0].astype('float32')
    return embedding_cache[text]

def retrieve_lore(query, k=2):
    query_emb = np.array([cached_embed(query)])
    D, I = faiss_index.search(query_emb, k)
    return [lore[i] for i in I[0]]

def add_new_lore(new_fact):
    lore.append(new_fact)
    new_emb = embedder.encode([new_fact]).astype('float32')
    faiss_index.add(new_emb)

# --- 3. Inventory and Game State Helpers ---
def update_inventory(story, inventory):
    additions = re.findall(r"(?:pick up|found|take|acquire|obtain) (?:a|an|the)? ([\w\s]+?)(?: from| and|\.|,)", story, re.IGNORECASE)
    removals = re.findall(r"(?:use|drop|lose|discard) (?:a|an|the)? ([\w\s]+?)(?: and|\.|,)", story, re.IGNORECASE)
    additions = [item.strip().lower() for item in additions]
    removals = [item.strip().lower() for item in removals]
    for item in additions:
        if item and item not in inventory:
            inventory.append(item)
    for item in removals:
        if item in inventory:
            inventory.remove(item)
    return inventory, additions, removals

# --- 4. Story Generation Function ---
def generate_story(prompt, history, inventory):
    system_prompt = (
        "You are a text adventure game engine. "
        "Continue the story based ONLY on the most recent player action. "
        "Give the player tasks, and update the inventory if needed. "
        "If the player picks up or uses an item, mention it clearly. "
        "Keep the story engaging and interactive.\n"
    )
    retrieved = retrieve_lore(prompt, k=2)
    lore_str = "\n".join(f"- {fact}" for fact in retrieved)
    lore_context = f"Relevant Lore:\n{lore_str}\n\n"
    inventory_str = f"Inventory: {', '.join(inventory) if inventory else 'Empty'}\n"
    last_game = next((h for h in reversed(history) if h.startswith("Game:")), "Game: The adventure begins...")
    full_prompt = (
        f"{system_prompt}"
        f"{lore_context}"
        f"{inventory_str}"
        f"{last_game}\n"
        f"Player action: {prompt}\n"
        f"Game:"
    )
    output = model(full_prompt, max_new_tokens=150)
    return str(output).strip()

# --- 5. Main Game Loop ---
def main():
    print("Welcome to the Text Adventure Game!")
    theme = input("Enter a theme for your adventure: ")
    intro_prompt = f"Begin an adventure based on the theme: {theme}"
    inventory = []
    history = [f"Theme: {theme}"]
    intro_story = generate_story(intro_prompt, [], inventory)
    history.append(f"Game: {intro_story}")

    # Print the intro story immediately
    print("\nGame: " + intro_story)

    turn = 0  # track turns for NPC cooldowns

    while True:
        user_input = input("Your action: ").strip()
        if user_input.lower() in ["quit", "exit"]:
            print("Thanks for playing!")
            break
        if not user_input:
            print("Please enter an action.")
            continue

        turn += 1
        prev_inventory = inventory[:]
        story = generate_story(user_input, history, inventory)
        inventory, added, removed = update_inventory(story, inventory)
        history.append(f"Player: {user_input}")
        history.append(f"Game: {story}")

        # Print the story continuation immediately
        print("\nGame: " + story)

        # --- NPCs act/respond ---
        npc_responses = npc_act_and_respond(npc_agents, user_input, story, turn)
        for resp in npc_responses:
            print(resp)
        if npc_responses:
            history.append("NPCs: " + " | ".join(npc_responses))

        delta = []
        if added:
            delta.append("+" + ", ".join(added))
        if removed:
            delta.append("-" + ", ".join(removed))
        delta_str = f" [{' | '.join(delta)}]" if delta else ""
        print(f"\n[Inventory: {', '.join(inventory) if inventory else 'Empty'}]{delta_str}")

    with open("adventure_log.json", "w") as f:
        json.dump({"history": history, "inventory": inventory, "npcs": npc_agents}, f, indent=2)

if __name__ == "__main__":
    main()