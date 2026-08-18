import json, os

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

A_words = [
    ('confidence', 'B1', 'a feeling of certainty about your own abilities'),
    ('fern', 'B1', 'a plant with feathery leaves and no flowers that grows in damp places'),
    ('cinder', 'B1', 'a small piece of partly burnt coal or wood'),
    ('skeleton', 'B1', 'the framework of bones supporting the body of a person or animal'),
    ('razor', 'B1', 'a sharp-edged instrument used for shaving'),
    ('pebble', 'B1', 'a small smooth rounded stone'),
    ('glacier', 'B1', 'a large slow-moving mass of ice in a mountain valley'),
    ('diamond', 'B1', 'a very hard precious gemstone that is clear and bright'),
    ('parliament', 'B1', 'the group of elected representatives who make laws in a country'),
    ('cactus', 'B1', 'a plant with thick stems and sharp spines that grows in dry regions'),
]

B_words = [
    ('cynicism', 'B2', 'a belief that people are motivated purely by self-interest',
     "Q&A: What is 'cynicism'? It is a belief that people are motivated purely by self-interest.",
     'out_human_test/images/00010_3e9bcd24c7.png'),
    ('municipality', 'B2', 'a town or district with its own local government',
     "Mini-story: Once upon a time, a municipality — a town with its own local government — had to make a big decision.",
     'out_human_test/images/00011_f93a48abb0.png'),
    ('archipelago', 'B2', 'a group of islands',
     "Hook: Unlike a single island, an archipelago is a whole group of islands scattered across the sea.",
     'out_human_test/images/00012_15f13d93cc.png'),
    ('antenna', 'B2', 'a device for sending or receiving radio or television signals',
     "Q&A: What is 'antenna'? It is a device for sending or receiving radio or television signals.",
     'out_human_test/images/00013_756582b0ca.png'),
    ('cobblestone', 'B2', 'a rounded stone used to pave roads and streets',
     "Mini-story: The old town square was lined with cobblestones — rounded stones paving every road and street.",
     'out_human_test/images/00014_ce412d2607.png'),
    ('prism', 'B2', 'a transparent block that separates white light into the colours of the spectrum',
     "Hook: Unlike a mirror, a prism is a transparent block that splits white light into all the colours of the rainbow.",
     'out_human_test/images/00015_3a6e4d57c2.png'),
    ('quartz', 'B2', 'a hard mineral found in many rocks and used in electronic devices',
     "Q&A: What is 'quartz'? A hard mineral found in rocks, used in electronic devices like watches.",
     'out_human_test/images/00016_c2b2d94ff4.png'),
    ('ambiguity', 'B2', 'the quality of having more than one possible meaning or interpretation',
     "Mini-story: The sign read 'Fine for parking here' — its ambiguity gave it more than one possible meaning.",
     'out_human_test/images/00017_a6485f2d11.png'),
    ('deterioration', 'B2', 'the process of becoming worse in quality or condition',
     "Hook: Unlike improvement, deterioration is the gradual process of becoming worse in quality.",
     'out_human_test/images/00018_542181ec8f.png'),
    ('nostalgia', 'B2', 'a sentimental longing or affection for the past',
     "Q&A: What is 'nostalgia'? A sentimental longing or warm affection for the past.",
     'out_human_test/images/00019_224ccfe50e.png'),
]

C_words = [
    ('disillusionment', 'C1', 'disappointment at discovering that something is not as good as believed',
     "Picture peeling a shiny golden wrapper to find a cracked hollow chocolate inside — that hollow feeling is disillusionment: reality not matching your hopes.",
     'out_human_test/images/00020_2f83b1e76e.png'),
    ('arbitration', 'C1', 'the use of an independent person to settle a dispute out of court',
     "Picture an 'arbiter' — a wise referee in a striped shirt stepping between two arguing teams — arbitration is letting that neutral ref make the final call.",
     'out_human_test/images/00021_1748b21606.png'),
    ('melancholy', 'C1', 'a feeling of pensive sadness without an obvious cause',
     "Think of a lone violin playing in an empty hall at dusk — melancholy is that quiet, unexplained sadness drifting over you like autumn mist.",
     'out_human_test/images/00022_f76e6ea3bf.png'),
    ('impunity', 'C1', 'freedom from punishment or harmful consequences for one\'s actions',
     "Hear 'im-PUNI-ty' — PUNI sounds like 'punish'. Impunity means the punishment is removed: acting with zero consequences.",
     'out_human_test/images/00023_6c7cd4a418.png'),
    ('magnanimity', 'C1', 'generosity and nobility of spirit especially towards a rival',
     "MAGNA (great) + ANIMUS (spirit) = magnanimity. A conquering king who spares his enemy and offers a feast — that noble bigheartedness.",
     'out_human_test/images/00024_04a0cc6ea3.png'),
    ('deference', 'C1', 'respectful submission to the wishes or judgement of another',
     "Picture an apprentice who always steps aside and says 'after you' to the master — that respectful step-back is deference.",
     'out_human_test/images/00025_5b741db9d8.png'),
    ('altruism', 'C1', 'unselfish concern for the welfare and happiness of other people',
     "Picture a superhero called 'Al True-ism' who never keeps the reward — always gives it to others. Altruism is caring purely for others.",
     'out_human_test/images/00026_6fc55fb67a.png'),
    ('cohesion', 'C1', 'the action of forming a unified whole',
     "Imagine magnets clicking into one solid block — cohesion is that invisible force pulling parts into a unified, inseparable whole.",
     'out_human_test/images/00027_d7f7c9614f.png'),
    ('antipathy', 'C1', 'a strong feeling of dislike towards someone or something',
     "ANTI (against) + PATHY (feeling) = antipathy. If empathy is feeling WITH someone, antipathy is feeling AGAINST them.",
     'out_human_test/images/00028_e753427434.png'),
    ('eloquence', 'C1', 'the ability to speak or write fluently and persuasively',
     "Picture a golden-voiced orator whose words flow like a river sweeping the crowd along — that magnetic fluid power is eloquence.",
     'out_human_test/images/00029_b7a01e27c6.png'),
]

lines_A = []
for w, c, g in A_words:
    lines_A.append(
        '                { word: "' + w + '", cefr: "' + c + '", gloss: "' + g +
        '", mnemonic: null, image: null' +
        ', mnemonic_llm: "' + mnem(w) + '", image_llm: "' + img_path(w) + '" }'
    )

lines_B = []
for w, c, g, m_t, img_t in B_words:
    lines_B.append(
        '                { word: "' + w + '", cefr: "' + c + '", gloss: "' + g +
        '", mnemonic: "' + js_str(m_t) + '", image: "' + img_t +
        '", mnemonic_llm: "' + mnem(w) + '", image_llm: "' + img_path(w) + '" }'
    )

lines_C = []
for w, c, g, m_t, img_t in C_words:
    lines_C.append(
        '                { word: "' + w + '", cefr: "' + c + '", gloss: "' + g +
        '", mnemonic: "' + js_str(m_t) + '", image: "' + img_t +
        '", mnemonic_llm: "' + mnem(w) + '", image_llm: "' + img_path(w) + '" }'
    )

print('A:')
print(',\n'.join(lines_A))
print('\nB:')
print(',\n'.join(lines_B))
print('\nC:')
print(',\n'.join(lines_C))
