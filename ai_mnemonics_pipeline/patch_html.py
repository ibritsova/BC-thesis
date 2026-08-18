import json, os, re

with open('out_llm_merged/results.jsonl') as f:
    llm = {}
    for line in f:
        line = line.strip()
        if line:
            c = json.loads(line)
            llm[c['word']] = c

def js_str(s):
    s = s.replace('\\', '\\\\')
    s = s.replace('"', '\\"')
    s = s.replace('\n', ' ')
    s = s.replace('\r', '')
    return s

def img_path(word):
    return llm[word]['image_path'].replace(os.sep, '/')

def mnem(word):
    return js_str(llm[word]['mnemonic_text'])

with open('human_test.html', encoding='utf-8') as f:
    html = f.read()

new_A = '''\
            A: [
                { word: "confidence", cefr: "B1", gloss: "a feeling of certainty about your own abilities", mnemonic: null, image: null, mnemonic_llm: "''' + mnem('confidence') + '''", image_llm: "''' + img_path('confidence') + '''" },
                { word: "fern", cefr: "B1", gloss: "a plant with feathery leaves and no flowers that grows in damp places", mnemonic: null, image: null, mnemonic_llm: "''' + mnem('fern') + '''", image_llm: "''' + img_path('fern') + '''" },
                { word: "cinder", cefr: "B1", gloss: "a small piece of partly burnt coal or wood", mnemonic: null, image: null, mnemonic_llm: "''' + mnem('cinder') + '''", image_llm: "''' + img_path('cinder') + '''" },
                { word: "skeleton", cefr: "B1", gloss: "the framework of bones supporting the body of a person or animal", mnemonic: null, image: null, mnemonic_llm: "''' + mnem('skeleton') + '''", image_llm: "''' + img_path('skeleton') + '''" },
                { word: "razor", cefr: "B1", gloss: "a sharp-edged instrument used for shaving", mnemonic: null, image: null, mnemonic_llm: "''' + mnem('razor') + '''", image_llm: "''' + img_path('razor') + '''" },
                { word: "pebble", cefr: "B1", gloss: "a small smooth rounded stone", mnemonic: null, image: null, mnemonic_llm: "''' + mnem('pebble') + '''", image_llm: "''' + img_path('pebble') + '''" },
                { word: "glacier", cefr: "B1", gloss: "a large slow-moving mass of ice in a mountain valley", mnemonic: null, image: null, mnemonic_llm: "''' + mnem('glacier') + '''", image_llm: "''' + img_path('glacier') + '''" },
                { word: "diamond", cefr: "B1", gloss: "a very hard precious gemstone that is clear and bright", mnemonic: null, image: null, mnemonic_llm: "''' + mnem('diamond') + '''", image_llm: "''' + img_path('diamond') + '''" },
                { word: "parliament", cefr: "B1", gloss: "the group of elected representatives who make laws in a country", mnemonic: null, image: null, mnemonic_llm: "''' + mnem('parliament') + '''", image_llm: "''' + img_path('parliament') + '''" },
                { word: "cactus", cefr: "B1", gloss: "a plant with thick stems and sharp spines that grows in dry regions", mnemonic: null, image: null, mnemonic_llm: "''' + mnem('cactus') + '''", image_llm: "''' + img_path('cactus') + '''" },
            ],'''

new_B = '''\
            B: [
                { word: "cynicism", cefr: "B2", gloss: "a belief that people are motivated purely by self-interest", mnemonic: "Q&A: What is \\'cynicism\\'? It is a belief that people are motivated purely by self-interest.", image: "out_human_test/images/00010_3e9bcd24c7.png", mnemonic_llm: "''' + mnem('cynicism') + '''", image_llm: "''' + img_path('cynicism') + '''" },
                { word: "municipality", cefr: "B2", gloss: "a town or district with its own local government", mnemonic: "Mini-story: Once upon a time, a municipality — a town with its own local government — had to make a big decision.", image: "out_human_test/images/00011_f93a48abb0.png", mnemonic_llm: "''' + mnem('municipality') + '''", image_llm: "''' + img_path('municipality') + '''" },
                { word: "archipelago", cefr: "B2", gloss: "a group of islands", mnemonic: "Hook: Unlike a single island, an archipelago is a whole group of islands scattered across the sea.", image: "out_human_test/images/00012_15f13d93cc.png", mnemonic_llm: "''' + mnem('archipelago') + '''", image_llm: "''' + img_path('archipelago') + '''" },
                { word: "antenna", cefr: "B2", gloss: "a device for sending or receiving radio or television signals", mnemonic: "Q&A: What is \\'antenna\\'? It is a device for sending or receiving radio or television signals.", image: "out_human_test/images/00013_756582b0ca.png", mnemonic_llm: "''' + mnem('antenna') + '''", image_llm: "''' + img_path('antenna') + '''" },
                { word: "cobblestone", cefr: "B2", gloss: "a rounded stone used to pave roads and streets", mnemonic: "Mini-story: The old town square was lined with cobblestones — rounded stones paving every road and street.", image: "out_human_test/images/00014_ce412d2607.png", mnemonic_llm: "''' + mnem('cobblestone') + '''", image_llm: "''' + img_path('cobblestone') + '''" },
                { word: "prism", cefr: "B2", gloss: "a transparent block that separates white light into the colours of the spectrum", mnemonic: "Hook: Unlike a mirror, a prism is a transparent block that splits white light into all the colours of the rainbow.", image: "out_human_test/images/00015_3a6e4d57c2.png", mnemonic_llm: "''' + mnem('prism') + '''", image_llm: "''' + img_path('prism') + '''" },
                { word: "quartz", cefr: "B2", gloss: "a hard mineral found in many rocks and used in electronic devices", mnemonic: "Q&A: What is \\'quartz\\'? A hard mineral found in rocks, used in electronic devices like watches.", image: "out_human_test/images/00016_c2b2d94ff4.png", mnemonic_llm: "''' + mnem('quartz') + '''", image_llm: "''' + img_path('quartz') + '''" },
                { word: "ambiguity", cefr: "B2", gloss: "the quality of having more than one possible meaning or interpretation", mnemonic: "Mini-story: The sign read \\'Fine for parking here\\' — its ambiguity gave it more than one possible meaning.", image: "out_human_test/images/00017_a6485f2d11.png", mnemonic_llm: "''' + mnem('ambiguity') + '''", image_llm: "''' + img_path('ambiguity') + '''" },
                { word: "deterioration", cefr: "B2", gloss: "the process of becoming worse in quality or condition", mnemonic: "Hook: Unlike improvement, deterioration is the gradual process of becoming worse in quality.", image: "out_human_test/images/00018_542181ec8f.png", mnemonic_llm: "''' + mnem('deterioration') + '''", image_llm: "''' + img_path('deterioration') + '''" },
                { word: "nostalgia", cefr: "B2", gloss: "a sentimental longing or affection for the past", mnemonic: "Q&A: What is \\'nostalgia\\'? A sentimental longing or warm affection for the past.", image: "out_human_test/images/00019_224ccfe50e.png", mnemonic_llm: "''' + mnem('nostalgia') + '''", image_llm: "''' + img_path('nostalgia') + '''" },
            ],'''

new_C = '''\
            C: [
                { word: "disillusionment", cefr: "C1", gloss: "disappointment at discovering that something is not as good as believed", mnemonic: "Picture peeling a shiny golden wrapper to find a cracked hollow chocolate inside — that hollow feeling is disillusionment: reality not matching your hopes.", image: "out_human_test/images/00020_2f83b1e76e.png", mnemonic_llm: "''' + mnem('disillusionment') + '''", image_llm: "''' + img_path('disillusionment') + '''" },
                { word: "arbitration", cefr: "C1", gloss: "the use of an independent person to settle a dispute out of court", mnemonic: "Picture an \\'arbiter\\' — a wise referee in a striped shirt stepping between two arguing teams — arbitration is letting that neutral ref make the final call.", image: "out_human_test/images/00021_1748b21606.png", mnemonic_llm: "''' + mnem('arbitration') + '''", image_llm: "''' + img_path('arbitration') + '''" },
                { word: "melancholy", cefr: "C1", gloss: "a feeling of pensive sadness without an obvious cause", mnemonic: "Think of a lone violin playing in an empty hall at dusk — melancholy is that quiet, unexplained sadness drifting over you like autumn mist.", image: "out_human_test/images/00022_f76e6ea3bf.png", mnemonic_llm: "''' + mnem('melancholy') + '''", image_llm: "''' + img_path('melancholy') + '''" },
                { word: "impunity", cefr: "C1", gloss: "freedom from punishment or harmful consequences for one\\'s actions", mnemonic: "Hear \\'im-PUNI-ty\\' — PUNI sounds like \\'punish\\'. Impunity means the punishment is removed: acting with zero consequences.", image: "out_human_test/images/00023_6c7cd4a418.png", mnemonic_llm: "''' + mnem('impunity') + '''", image_llm: "''' + img_path('impunity') + '''" },
                { word: "magnanimity", cefr: "C1", gloss: "generosity and nobility of spirit especially towards a rival", mnemonic: "MAGNA (great) + ANIMUS (spirit) = magnanimity. A conquering king who spares his enemy and offers a feast — that noble bigheartedness.", image: "out_human_test/images/00024_04a0cc6ea3.png", mnemonic_llm: "''' + mnem('magnanimity') + '''", image_llm: "''' + img_path('magnanimity') + '''" },
                { word: "deference", cefr: "C1", gloss: "respectful submission to the wishes or judgement of another", mnemonic: "Picture an apprentice who always steps aside and says \\'after you\\' to the master — that respectful step-back is deference.", image: "out_human_test/images/00025_5b741db9d8.png", mnemonic_llm: "''' + mnem('deference') + '''", image_llm: "''' + img_path('deference') + '''" },
                { word: "altruism", cefr: "C1", gloss: "unselfish concern for the welfare and happiness of other people", mnemonic: "Picture a superhero called \\'Al True-ism\\' who never keeps the reward — always gives it to others. Altruism is caring purely for others.", image: "out_human_test/images/00026_6fc55fb67a.png", mnemonic_llm: "''' + mnem('altruism') + '''", image_llm: "''' + img_path('altruism') + '''" },
                { word: "cohesion", cefr: "C1", gloss: "the action of forming a unified whole", mnemonic: "Imagine magnets clicking into one solid block — cohesion is that invisible force pulling parts into a unified, inseparable whole.", image: "out_human_test/images/00027_d7f7c9614f.png", mnemonic_llm: "''' + mnem('cohesion') + '''", image_llm: "''' + img_path('cohesion') + '''" },
                { word: "antipathy", cefr: "C1", gloss: "a strong feeling of dislike towards someone or something", mnemonic: "ANTI (against) + PATHY (feeling) = antipathy. If empathy is feeling WITH someone, antipathy is feeling AGAINST them.", image: "out_human_test/images/00028_e753427434.png", mnemonic_llm: "''' + mnem('antipathy') + '''", image_llm: "''' + img_path('antipathy') + '''" },
                { word: "eloquence", cefr: "C1", gloss: "the ability to speak or write fluently and persuasively", mnemonic: "Picture a golden-voiced orator whose words flow like a river sweeping the crowd along — that magnetic fluid power is eloquence.", image: "out_human_test/images/00029_b7a01e27c6.png", mnemonic_llm: "''' + mnem('eloquence') + '''", image_llm: "''' + img_path('eloquence') + '''" },
            ]'''

html = re.sub(
    r'A: \[\s*\{[^]]*?\},?\s*\],',
    new_A,
    html, flags=re.DOTALL
)
html = re.sub(
    r'B: \[\s*\{[^]]*?\},?\s*\],',
    new_B,
    html, flags=re.DOTALL
)
html = re.sub(
    r'C: \[\s*\{[^]]*?\},?\s*\]\s*\};',
    new_C + '\n        };',
    html, flags=re.DOTALL
)

old_show_img = '''            const mn = document.getElementById('fc-mnemonic');
            if (item.mnemonic) {
                const s = item.condition === 'template' ? 't-style' : 'l-style';
                mn.innerHTML = `<div class="mnemonic-block ${s}">
      <div class="mnemonic-label">🧠 Mnemonic</div>${item.mnemonic}</div>`;
            } else { mn.innerHTML = ''; }

            const im = document.getElementById('fc-image');
            if (item.image) {
                im.innerHTML = `<img src="${item.image}" style="width:100%;max-height:240px;object-fit:cover;border-radius:8px;border:1px solid var(--border);margin-bottom:18px" alt="${item.word}">`;
            } else if (item.condition !== 'baseline') {'''

new_show_img = '''            const mn = document.getElementById('fc-mnemonic');
            var useMnem = item.condition === 'llm' ? (item.mnemonic_llm || item.mnemonic) : item.mnemonic;
            if (useMnem) {
                const s = item.condition === 'template' ? 't-style' : 'l-style';
                mn.innerHTML = '<div class="mnemonic-block ' + s + '"><div class="mnemonic-label">🧠 Mnemonic</div>' + useMnem + '</div>';
            } else { mn.innerHTML = ''; }

            const im = document.getElementById('fc-image');
            var useImg = item.condition === 'llm' ? (item.image_llm || item.image) : item.image;
            if (useImg) {
                im.innerHTML = '<img src="' + useImg + '" style="width:100%;max-height:240px;object-fit:cover;border-radius:8px;border:1px solid var(--border);margin-bottom:18px" alt="' + item.word + '">';
            } else if (item.condition !== 'baseline') {'''

html = html.replace(old_show_img, new_show_img)

with open('human_test.html', 'w', encoding='utf-8') as f:
    f.write(html)

print('Done! human_test.html updated.')
