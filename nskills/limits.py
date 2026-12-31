"""Yes/no questions about a limit: "Is it open on Thursday at 7 pm?", "Can a 12 year old train alone?". A small model finds the rule in the text, but it cannot compare: it says
that 7 pm is after 8 pm. So the model picks the rule, the comparisons are computed here, and the model concludes yes or no from both. The reply quotes the statement of the text.
The detector reads such a question in three wordings, since a value that the text never names looks to it like a missing fact.
shortcut: one value per question, English and Portuguese; upgrade when questions with two values are measured."""
import re
import torch
from nskills import context
WORDS = {w: i for i, ws in enumerate(("zero", "one", "two|dois|duas", "three|três", "four|quatro", "five|cinco", "six|seis", "seven|sete", "eight|oito", "nine|nove", "ten|dez", "eleven|onze", "twelve|doze")) for w in ws.split("|")}
UNITS = {"minute": 1 / 60, "minuto": 1 / 60, "hour": 1, "hora": 1, "day": 24, "dia": 24, "week": 168, "semana": 168, "month": 720, "mês": 720, "mes": 720, "mese": 720, "year": 8760, "ano": 8760}
OPEN = re.compile(r"^\W*(what|when|where|who|whom|whose|which|why|how|qual|quais|quando|onde|por que|porque|como|quanto|quanta|quantos|quantas|que|o que|até|a que|de quem)\b", re.I)
CLOCK = re.compile(r"\b(\d{1,2})(?::(\d\d))?\s*([ap])\.?m\b|\b(\d{1,2})\s*h\s*(\d\d)?\b|\b(\d{1,2}):(\d\d)\b|\b(noon|midnight|meio-dia|meia-noite)\b", re.I)
_THOUSANDS = r"[1-9]\d{0,2}(?:[.,]\d{3})+(?!\d)"  # 1,500 and 1.500 are the same number in the two languages; three decimals are not expected in a rule
NUMBER = re.compile(rf"(?<![\w.,])({_THOUSANDS}(?:[.,]\d{{1,2}}(?!\d))?|\d+(?:[.,]\d+)?)[\s-]*(?:working |business )?(%|[a-zà-ÿ]+)?", re.I)
_LASTS = re.compile(r"(?<!às )(?<!as )(?<!at )(?<!das )\b(\d{1,3})\s*h\b(?=\s+(?:antes|before|de antecedência|in advance|ahead|notice)\b)|\b(2[5-9]|[3-9]\d|\d{3})\s*h\b", re.I)  # "24h before" and "48h" are durations
_SHARED = re.compile(r"\b(\d{1,2})(:\d\d)?(\s*(?:to|until|-|–)\s*|\s+and\s+)(\d{1,2})(:\d\d)?\s*([ap])\.?m\b", re.I)
_SIZES = {w: (kind, size) for kind, size, ws in (("length", 1, "cm centimetre centimeter centímetro"), ("length", 100, "m metre meter metro"), ("length", 1e5, "km kilometre kilometer quilômetro"), ("weight", 1, "g gram grama"),
          ("weight", 1000, "kg kilo quilo kilogram quilograma"), ("volume", 1, "ml millilitre milliliter mililitro"), ("volume", 1000, "l litre liter litro"), ("dollar", 1, "dollar dólar"), ("real", 1, "real reais"), ("euro", 1, "euro"), ("speed", 1, "kmh")) for w in ws.split()}
_NTH = r"(?!\s+(?:via|vez|parcela|mensalidade|aula|sessão|consulta|dose|semana|etapa|fase|tentativa|opção|pessoa|unidade|edição|chamada|avaliação|série|categoria|classe|turma|rodada|viagem|visita|bola|lavagem|compra|página)\b)"  # "a segunda via" is no Monday
DAYS = {"en": "monday tuesday wednesday thursday friday saturday sunday".split(), "pt": "segunda terça quarta quinta sexta sábado domingo".split()}
RANGE = re.compile(r"(?:from|between|das|de|entre|às)?\s*(\S+(?: [ap]m)?)\s+(?:to|and|às|a|e|until|até)\s+(?:as |às )?(\S+(?: [ap]m)?)", re.I)
PICK = {"en": ("Copy from the reference the rule that decides the question. Examples of the form, from other texts:", "Rule",
               (("Can I swim on Sunday at 4 pm?", "The pool opens at 8 am. On Sundays it closes at 1 pm."), ("Can my son ride if he is 120 cm tall?", "Riders must be at least 140 cm tall."), ("Can I enter at 2 pm?", "The gate is locked between 1 pm and 3 pm."))),
        "pt": ("Copie da referência a regra que decide a pergunta. Exemplos da forma, de outros textos:", "Regra",
               (("Posso nadar no domingo às 16h?", "A piscina abre às 8h. No domingo ela fecha às 13h."), ("Meu filho de 120 cm pode ir no brinquedo?", "É preciso ter pelo menos 140 cm de altura."), ("Posso entrar às 14h?", "O portão fica trancado entre 13h e 15h.")))}
HEAD = {"en": "Answer each question with Yes or No, from the rule and the comparison.", "pt": "Responda cada pergunta com Sim ou Não, a partir da regra e da comparação."}
FORM = {"en": "Rule: {}\nComparison: {}\nQuestion: {}\nAnswer:", "pt": "Regra: {}\nComparação: {}\nPergunta: {}\nResposta:"}
SLACK = 2.0    # a detector score up to here still lets a limit question look for its rule; without a rule it is denied. Chosen on development questions
HOURS = 5.0    # the same for "is it open at 9 am?", and then only the comparison by code counts, never the model's guess
YES_AT = -2.0  # margin of yes over no; the model leans to no, chosen on development questions
SAY = {"en": ("Yes", "No"), "pt": ("Sim", "Não")}
QUOTE = {"en": '{}. The text says: "{}"', "pt": '{}. O texto diz: "{}"'}
SHOTS = {"en": (("The pool opens at 8 am. On Sundays it closes at 1 pm.", "Can I swim on Sunday at 4 pm?", 1), ("Riders must be at least 140 cm tall.", "Can my son ride if he is 155 cm tall?", 0), ("Applications must arrive within 10 days of the exam.", "Can I still apply 6 days after the exam?", 0),
                ("The gate is locked between 1 pm and 3 pm.", "Can I enter at 2 pm?", 1), ("The library closes at 7 pm.", "Is the library open at 6 pm?", 0), ("Tickets must be bought 5 days ahead.", "Can I buy a ticket now for tomorrow?", 1), ("Nobody under 18 may enter without a parent.", "Can a 20 year old enter without a parent?", 0),
                ("The night bus runs from 11 pm to 5 am.", "Is there a night bus at 3 am?", 0), ("Lunch is served from 12 to 2 pm.", "Can I still have lunch at 2:30 pm?", 1), ("The hall holds at most 200 people.", "Is the hall big enough for 150 people?", 0), ("Visits start at 9 am.", "Can I visit at 11 am?", 0), ("Boarding begins at 5 pm.", "Can I board at 6 pm?", 0), ("If a parcel is lost, report it within 20 days.", "My parcel is lost, can I still report it after 12 days?", 0), ("Guests under 16 may only swim with an adult.", "Can a 17 year old swim without an adult?", 0), ("The watch has a 90-day guarantee.", "Is the watch still under guarantee after 120 days?", 1)),
         "pt": (("A piscina abre às 8h. No domingo ela fecha às 13h.", "Posso nadar no domingo às 16h?", 1), ("É preciso ter pelo menos 140 cm de altura.", "Meu filho de 155 cm pode ir no brinquedo?", 0), ("As inscrições são aceitas até 10 dias depois da prova.", "Ainda posso me inscrever 6 dias depois da prova?", 0),
                ("O portão fica trancado entre 13h e 15h.", "Posso entrar às 14h?", 1), ("A biblioteca fecha às 19h.", "A biblioteca está aberta às 18h?", 0), ("Ingressos devem ser comprados com 5 dias de antecedência.", "Posso comprar um ingresso hoje para amanhã?", 1), ("Menores de 18 anos só entram com um responsável.", "Alguém de 20 anos pode entrar sem um responsável?", 0),
                ("O ônibus noturno circula das 23h às 5h.", "Tem ônibus noturno às 3h?", 0), ("O almoço é servido das 12h às 14h.", "Ainda dá para almoçar às 14h30?", 1), ("O auditório comporta no máximo 200 pessoas.", "O auditório serve para 150 pessoas?", 0), ("As visitas começam às 9h.", "Posso visitar às 11h?", 0), ("O embarque começa às 17h.", "Posso embarcar às 18h?", 0), ("Se a encomenda sumir, avise em até 20 dias.", "Minha encomenda sumiu, ainda posso avisar depois de 12 dias?", 0), ("Hóspedes com menos de 16 anos só nadam com um adulto.", "Alguém de 17 anos pode nadar sem um adulto?", 0), ("O relógio tem garantia de 90 dias.", "O relógio ainda está na garantia depois de 120 dias?", 1))}


def _number(s):
    m = re.fullmatch(rf"({_THOUSANDS})(?:[.,](\d+))?", s)
    return float(re.sub(r"[.,]", "", m[1]) + "." + (m[2] or "0")) if m else float(s.replace(",", "."))


def _hours(t):
    """Writes out what the text leaves to the reader: "24h before" is a duration, and in "from 1 to 5 pm" the 1 is 1 pm, but in "from 9 to 5 pm" the 9 is 9 am."""
    def both(m):
        if m[3].strip().lower() == "and" and not re.search(r"between\s+$", m.string[:m.start()], re.I):
            return m[0]
        a, b = (int(h) % 12 + int((x or ":0")[1:]) / 60 for h, x in ((m[1], m[2]), (m[4], m[5])))  # in the same half of the day
        half = m[6].lower() if a < b else "ap"[m[6].lower() == "a"]
        return f"{m[1]}{m[2] or ''} {half}m{m[3]}{m[4]}{m[5] or ''} {m[6]}m"
    t = re.sub(r"\bkm ?/ ?h\b|\bkm (?:per hour|an hour|por hora)\b", "kmh", t)
    t = re.sub(r"\b(\d[\d.,]*)(\s*(?:to|a|and|e|-|–)\s*)(\d(?:[\d.,]*\d)?\s*([a-zà-ÿ]+))", lambda m: f"{m[1]} {m[4]}{m[2]}{m[3]}" if _size(m[4]) or m[2].strip() in ("to", "a") and len(m[4]) > 3 and not {m[4], m[4][:-1]} & {*UNITS} else m[0], t)  # 22 to 42 cm, 8 to 20 players
    return _SHARED.sub(both, _LASTS.sub(lambda m: f"{m[1] or m[2]} hours", t))


def _size(unit):
    return next((_SIZES[u] for u in (unit or "", (unit or "")[:-1]) if u in _SIZES), None)


def values(t):
    """-> [(kind, number, unit)] in order of the text. kind: "clock" (hours), "time" (a duration in hours; unit = hours per unit) or "number" (unit = the word behind it)."""
    t, out = _hours(re.sub(r"\b\d+ ?(?:º|ª|°|o|st|nd|rd|th)? (?:piso|andar|floor)\b", " ", t.lower())), []  # "on the 3rd floor" is no 3 o'clock
    for m in CLOCK.finditer(t):
        a, b, half, c, d, e, f, w = m.groups()
        h = {"noon": 12, "meio-dia": 12}.get(w, 24) if w else int(a) % 12 + (12 if half == "p" else 0) + int(b or 0) / 60 if a else int(c or e) + int(d or f or 0) / 60
        out.append((m.start(), "clock", h, None))
    t = CLOCK.sub(lambda m: " " * len(m.group()), t)
    t = re.sub(r"\b(?:um|uma|one)(?=\s+(?:working |business )?(?:%s)s?\b)" % "|".join(UNITS), lambda m: "1".ljust(len(m.group())), t)  # "one day" is a value, "one cake" is not
    t = re.sub(r"[a-zà-ÿ]+", lambda m: str(WORDS[m.group()]).ljust(len(m.group())) if WORDS.get(m.group(), 1) != 1 else m.group(), t)
    for m in NUMBER.finditer(t):
        u, n = m.group(2) or "", _number(m.group(1))
        k = next((k for k in (u, u[:-1]) if k in UNITS), None)
        out.append((m.start(), "time", n * UNITS[k], UNITS[k]) if k else (m.start(), "number", n, u))
    out += [(m.start(), "time", 24.0, 24) for m in re.finditer(r"\b(tomorrow|amanhã)\b(?!\s+de\b)", t)]
    return [v[1:] for v in sorted(out, key=lambda v: v[0])]


def value(q):
    """The one value a yes/no question asks about, or None: then it is not a question for this module."""
    v = values(q)
    return v[0] if len(v) == 1 and not OPEN.match(q) else None


def opening(q):
    """Does the question ask whether a place is open at an hour?"""
    v = value(q)
    return bool(v and v[0] == "clock" and re.search(r"\b(?:open|abert[oa]s?|abrem?|funcionam?|atendem?)\b", q.lower()))


def wordings(q, lang):
    """The question as asked, without its value, and as a question for the limit itself."""
    bare = re.sub(r"\s+(?:at|às|for|after|on|only|depois de|de|com)?\s*(?=\?)", "", NUMBER.sub("", CLOCK.sub("", q)))
    return [q, bare, ({"en": "From when until when? ", "pt": "De quando até quando? "} if value(q)[0] == "clock" else {"en": "What is the limit? ", "pt": "Qual é o limite? "})[lang] + bare]


def pick(q, lang):
    head, rule, ex = PICK[lang]
    return head + "\n\n" + "\n\n".join(f"Question: {a}\n{rule}: {b}" for a, b in ex) + f"\n\nNow for the reference above.\nQuestion: {q}"


def _show(kind, n, unit, lang):
    if kind == "clock":
        return f"{int(n):02d}:{round(n % 1 * 60):02d}"
    if kind == "time":
        name = {8760: ("years", "anos"), 24: ("days", "dias"), 168: ("days", "dias"), 720: ("days", "dias")}.get(unit, ("hours", "horas"))[lang == "pt"]
        return f"{n / {8760: 8760, 24: 24, 168: 24, 720: 24}.get(unit, 1):g} {name}"
    return f"{n:.9g}"


def day_of(q, lang):
    return next((i for i, d in enumerate(DAYS[lang]) if re.search(rf"\b{d}{_NTH}", q.lower())), None)


def _closing(lang):
    """Finds "closed on Mondays and Tuesdays", "closed Monday to Wednesday", "às segundas fica fechado"; the days are its one group that matched."""
    one, on = rf"(?:{'|'.join(DAYS[lang])})(?:s|-feiras?)?\b", r"(?:(?:on|at|for|na|no|nas|nos|às|aos|em|every|toda|todo|the|a|as|os) )*"
    days = rf"{one}(?: (?:to|through|a|à|até) {one}|(?:, {on}{one})*,? (?:and|or|nor|e|ou|nem) {on}{one}(?!,? (?:to|through|from|a|à|até|das?|\d)))?"  # not the Tuesday of "closed on Mondays and Tuesday to Friday from 9"
    shut = r"(?:closed|not open|%s \w+|não abre|não funciona|fechad[oa])" % ("no" if lang == "en" else "nem")
    return re.compile(rf"{shut}(?: all day)?(?: (?:for|para) (?!{one})\w+)? {on}({days})|(?:except|exceto|menos) {on}({days})|\b({days}),?(?: (?!and\b|but\b|e\b|mas\b|\d)\w+){{0,3}}? (?:is|are|fica|ficamos|está|estamos) (?:closed|fechad[oa]s?)\b(?!(?: \w+){{0,3}} (?:\d|{one}))")


def shut(t, lang):
    """Days the sentence names only to say that they are closed: "does not open on Mondays"."""
    said = [next(filter(None, m.groups())) for m in _closing(lang).finditer(t.lower())]
    return sorted({i for s in said for i in (_spans(s, lang) or [{i for i, d in enumerate(DAYS[lang]) if re.search(rf"\b{d}", s)}])[0]})


def _open(t, day, lang):
    """The sentence without the days it calls closed, unless the question is about one of them."""
    return t if day in shut(t, lang) else _closing(lang).sub(" ", t.lower())


def named_days(t, day, lang):
    """Days a sentence names one by one, not as the ends of a span ("Monday to Friday"). Days it only calls closed do not count, except the one asked about."""
    D = DAYS[lang]
    span = rf"({'|'.join(D)})(?:s|-feira)?\s+(?:to|through|a|à|até)\s+({'|'.join(D)})"
    return [i for i, d in enumerate(D) if re.search(rf"\b{d}{_NTH}", re.sub(span, " ", _closing(lang).sub(" ", t.lower()))) or i == day and i in shut(t, lang)] + ([5, 6] if re.search(r"weekend|fi(?:m|ns) de semana", t.lower()) else [])


def _spans(t, lang):
    """The days of each "Monday to Friday" in the text."""
    D = DAYS[lang]
    return [{(D.index(a) + i) % 7 for i in range((D.index(b) - D.index(a)) % 7 + 1)} for a, b in re.findall(rf"\b({'|'.join(D)})(?:s|-feira)?\s+(?:to|through|a|à|até)\s+({'|'.join(D)})", t.lower())]


def _clauses(rule, lang):
    """The sentences of the rule, cut again where the hours of other days begin: "Monday to Friday from 8 am to 7 pm | and on Saturdays from 9 am to 1 pm"."""
    out, day = [], rf"(?:(?:and|but|e|mas)\s+)?(?:(?:on|at|from|aos?|às?|nos?|nas?|de|da)\s+)?(?:(?:the|os|as)\s+)?(?:{'|'.join(DAYS[lang])}|weekend|fi(?:m|ns) de semana)(?:[^,;]|,(?=\s*(?:(?:and|e|on|aos?|nos?|nas?)\s+)*(?:{'|'.join(DAYS[lang])}|holiday|feriad|(?:from|between|das?|entre)\s+\d)))*\d"  # commas only within "Saturdays, Sundays and holidays, from 10 am"
    for t in re.split(r"(?<=[.!?])\s+", rule):
        at = 0
        for m in re.finditer(rf"[,;]?\s+(?={day})", t, re.I):
            if re.search(r"\d", t[at:m.start()]):  # not yet in "on Tuesday | and Thursday from 4 pm": the first part has no hours of its own
                out.append(t[at:m.start()])
                at = m.end()
        out.append(t[at:])
    return out


def own_day(q, rule, lang):
    """-> (the sentences of the rule for the day asked about, the general ones). "On Thursdays it stays open until 8 pm" comes before the general hours on a Thursday and is left out on any other day."""
    S, day = _clauses(rule, lang), day_of(q, lang)
    if day is None:
        return rule, ""
    if any(day in d for t in S for d in _spans(_open(t, day, lang), lang)):  # "Monday to Thursday until 6 pm, Friday to Saturday until 9 pm"
        S = [t for t in S if not (P := _spans(_open(t, day, lang), lang)) or any(day in d for d in P)]
    single = lambda t: named_days(t, day, lang)
    own, general = [t for t in S if day in single(t)], [t for t in S if not single(t)]
    return (" ".join(own), " ".join(general)) if own else (" ".join(general), "")


def _ends(q, rule):
    """The values of the rule that can be compared with the one of the question."""
    kind, x, unit = value(q)
    ends, share, size = [], lambda u: u in ("%", "percent", "por"), _size(unit) if kind == "number" else None
    for k, n, u in values(rule):
        if k == "number" and share(u) != (kind == "number" and share(unit)):
            continue
        if k == "number" and kind == "clock" and n <= 24:
            k = "clock"
        elif k == "number" and kind == "time" and not _size(u) and (len(u) < 4 or u in ("must", "only", "with", "podem", "need")):
            k, n = "time", n * unit  # "under 14 may"
        elif k == kind == "number" and size:
            if (_size(u) or ("",))[0] != size[0]:
                continue  # 100 kg against 140 cm or 16 years
            n, u = n * _size(u)[1] / size[1], unit
        elif k == kind == "time" and u < 720 and re.search(r"\d+[- ]years?[- ]old|\bt(?:em|enho) \d+ anos|\bfilh[oa] de \d+ anos", q.lower()):
            continue  # a child of 6 years against "21 days before the flight"
        elif k == kind == "time" and u != unit and abs(n - x) < .015 * x:
            n = x  # 12 months are a year, although 12 times 30 days are not
        if k == kind and not (k == "number" and unit and len(unit) > 3 and len(u) > 3 and unit[:4] != u[:4] and not (_PEOPLE.match(unit) and _PEOPLE.match(u))):
            ends.append(n)
    return list(dict.fromkeys(ends))


_PEOPLE = re.compile(r"(?:people|persons?|players?|friends?|guests?|visitors?|pessoas?|jogador(?:es)?|amig[oa]s?|convidad[oa]s?|visitantes?)$")
_MAX = r"up to|at most|no more than|maximum of|max\.?|within|until|valid for|last for|kept for|keep [\w ]{0,20}for|até|no máximo|máximo de|dentro de|por até|val\w+ por|garantia (?:é )?de|(?:guarantee|warranty)(?: is| lasts)?(?: of| for)?|guard\w+ [\w ]{0,20}por"
_MIN = r"at least|minimum of|minimum|from|pelo menos|no mínimo|mínimo de|mínimo|a partir d[eao]s?"
_TWIST = r"\bnot\b|n't|\bwithout\b|\bhave to\b|\bneed|\bmust\b|\bpay|\bcost|\bextra\b|\bfee\b|\bcharge|\btoo\b|\blate\b|\bfine\b|\bexpire|\bnão\b|\bsem\b|\bprecis|\bpag|\bcust|\bmulta|\btaxa|\btarde\b|\bcobr|\bvence"


def bound(q, rule):
    """+1 when the one value of the rule is the most that is allowed, -1 when it is the least, None when the wording does not say or the question turns it around ("without", "do I have to")."""
    rule = re.sub(rf"\b(?:only|só|somente|apenas) (?=(?:{_MAX})\s+\d)", "", _hours(rule.lower()))  # "only up to 21 days before" is "up to 21 days before"
    if re.search(_TWIST, re.sub(r"free of charge|sem custo|de graça", "", q.lower())):
        return None
    if re.search(r"\b(?:can|may|could|allowed|pode|posso|podem|podemos)\b", q.lower()):
        if not re.search(r"\bwithout\b|\bsem\b", rule.lower()) and re.search(r"\bunder (?:the age of )?\d+ (?:years? )?(?:old )?(?:may not|can ?not|can't|are not allowed)|\bmenores de \d+ (?:anos )?não podem", rule.lower()):
            return -1  # "children under 7 may not"
    if re.search(r"\bexcept|\bonly\b|\bexceto|\bsó\b", rule.lower()) or re.search(r"\bnot\b|n't|\bnão\b", " ".join(c for c in re.split(r"[,;]\s|\.\s|\b(?:and|but|e|mas)\b", rule.lower()) if re.search(r"\d", c))):
        return None  # "18 months and does not cover the jug": only a "not" beside the number turns the rule around
    if re.search(r"\b(?:can|may|pode|posso|podem)\b", q.lower()) and re.search(r"\b(?:can|may|podem?)\b[^.]*\b(?:every|a cada) \d+|\b(?:waits?|esperam?|aguardam?)(?: at least| pelo menos)? \d+", rule.lower()):
        return -1  # "can give blood every 60 days", "wait 12 months"
    number = r"\s+(?:the\s+|as\s+|às\s+|o\s+)?\d[\d.,:h]*"
    if m := re.search(rf"\b(?:{_MAX}){number}([^.]*)", rule.lower()):  # "up to 5 days before" means 5 or more
        early = re.match(r"\s*(?:minut|hour|day|week|month|hora|dia|semana|mês|mes|h\b|min\b)\w*\s+(before|ahead|in advance|antes|de antecedência)", m[1])  # not "up to 2 flavours before you choose"
        window = early and early[1] not in ("before", "antes") and re.search(r"\b(?:book|reserv|agend|schedul)", rule) and not re.search(r"cancel|chang|alter|remarc|desmarc|reschedul", rule)  # "book up to 14 days in advance": 14 is the most
        return -1 if early and not window else 1
    if m := re.search(r"\b(?:(maximum|limit|máxim[oa]|limite)|minimum|mínim[oa])\b[^.,;:\d]{0,40}\b(?:is|are|é|são)(?: de)? \d", rule):  # "the maximum weight is 110 kg", "o peso máximo é de 110 kg"
        return 1 if m[1] else -1
    return -1 if re.search(rf"\b(?:{_MIN}){number}|\d\s*\w*\s*(?:or more|or older|ou mais)", rule.lower()) else 1 if re.search(r"\d[\d.,]*[ -]\w+ (?:guarantee|warranty)\b", rule.lower()) else None


def compare(q, rule, lang):
    """-> (what the rule says of the day and the value asked about, in short sentences; yes, no or None as far as hours and days alone decide it)."""
    kind, x, unit = value(q)
    en, D, day, out = lang == "en", DAYS[lang], day_of(q, lang), []
    own, general = own_day(q, rule, lang)
    closed = not own or day in shut(own, lang)  # every sentence of the rule is about other days: "Lessons are on Tuesday and Thursday, from 7 pm to 8 pm"
    own = own or rule
    low = _open(own, day, lang).lower()
    if day is not None:
        d = D[day]
        for a, b in re.findall(rf"\b({'|'.join(D)})(?:s|-feira)?\s+(?:to|through|a|à|até)\s+({'|'.join(D)})", low):
            inside = (day - D.index(a)) % 7 <= (D.index(b) - D.index(a)) % 7
            closed |= not inside
            out.append(f"{d.capitalize()} is {'' if inside else 'not '}one of the days from {a.capitalize()} to {b.capitalize()}." if en else f"{d.capitalize()} {'' if inside else 'não '}está entre {a} e {b}.")
        if re.search(r"weekend|weekday|fi(?:m|ns) de semana|dias? úte?i", low):
            closed |= day > 4 and not re.search(r"weekend|fi(?:m|ns) de semana", low)
            out.append(f"{d.capitalize()} is a {'weekend day' if day > 4 else 'weekday'}." if en else f"{d.capitalize()} é {'fim de semana' if day > 4 else 'dia útil'}.")
    ends, span = _ends(q, own), r"\b(from|between|das|de|entre)\b.*\b(to|and|às|a|e|until|até)\b|\d\s*(?:[ap]\.?m\.?|h\d*)?\s*(?:to|until|às|a|até|-|–)\s*\d"
    if kind == "clock" and len(ends) == 1 and re.search(r"\b(until|closes?|até|fecha(?:mos|m)?)\b", low) and (start := _ends(q, general)):
        ends = [start[0], ends[0]]  # that day only closes at another hour
        low = general.lower()
    elif not (kind == "clock" and len(ends) == 2 and (re.search(span, low) or re.search(r"(opens?|abr(?:e|imos|em)).*(closes?|fecha|lock|tranca)", low))):
        low = ""
    show = lambda n: _show(kind, n, unit, lang)
    if low:
        a, b = ends
        inside = a <= x < b if a < b else x >= a or x < b
        out.append(f"{show(x)} is {'inside' if inside else 'outside'} {show(a)} to {show(b)}." if en else f"{show(x)} está {'dentro' if inside else 'fora'} de {show(a)} a {show(b)}.")
        against = lambda t: bool(re.search(r"\bnot\b|n't|\bno\b|never|closed|locked|forbidden|except" if en else r"\bnão\b|nunca|fechad|trancad|proibid|exceto", t.lower()))
        return " ".join(out), False if closed else inside != (against(_closing(lang).sub(" ", low)) != against(q))  # "closed on Mondays" says nothing about a Saturday; the day asked about is in `closed`
    W = (("before", "exactly", "after") if kind == "clock" else ("less than", "exactly", "more than")) if en else (("antes das", "exatamente", "depois das") if kind == "clock" else ("menos que", "exatamente", "mais que"))
    verdict = None
    limit = own
    if len(ends) == 1 and kind == "number" and _size(unit):  # "3 dollars per kg, with a minimum of 5 kg": the minimum is not about dollars
        limit = " ".join(c for c in re.split(r"[,;]\s+|(?<=[.!?])\s+|\s(?:and|e)\s", own) if _ends(q, c)) or own
    if len(ends) == 1 and kind != "clock" and (side := bound(q, limit)):
        verdict = x <= ends[0] if side > 0 else x >= ends[0]
    elif len(ends) == 2 and kind == "number" and _PEOPLE.match(unit) and ends[0] < ends[1] and (r := re.search(r"\d (\w+) (?:to|a) \d", _hours(own.lower()))) and _PEOPLE.match(r[1]) and not re.search(_TWIST, q.lower()):
        verdict = ends[0] <= x <= ends[1]  # "groups of 8 to 20 players"
    elif len(ends) == 1 and kind == "clock" and not re.search(_TWIST, q.lower()):
        last = re.search(r"\blast\b|últim", own.lower())
        verdict = x <= ends[0] if last else x < ends[0] if re.search(r"\bcloses?\b|\bopen until\b|\bfecha(?:mos|m)?\b", own.lower()) else False if x < ends[0] and re.search(r"\bopens?\b|\babr(?:e|imos|em)\b", own.lower()) else None
    return " ".join(out + [f"{show(x)} {'is' if en else 'é'} {W[(x > n) - (x < n) + 1]} {show(n)}." for n in ends]), False if closed else verdict


@torch.no_grad()
def conclude(tok, model, q, rule, lang):
    """-> margin of yes over no."""
    q, rule = context.clean(tok, q), context.clean(tok, rule)
    msgs = [{"role": "system", "content": HEAD[lang]}]
    for r, a, no in SHOTS[lang]:
        msgs += [{"role": "user", "content": FORM[lang].format(own_day(a, r, lang)[0] or r, compare(a, r, lang)[0], a)}, {"role": "assistant", "content": SAY[lang][no]}]
    msgs.append({"role": "user", "content": FORM[lang].format(own_day(q, rule, lang)[0] or rule, compare(q, rule, lang)[0], q)})
    ids = tok(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True), return_tensors="pt", add_special_tokens=False)["input_ids"].to(next(model.parameters()).device)
    last = model(input_ids=ids, logits_to_keep=1).logits[0, -1].float()
    yes, no = (tok(w, add_special_tokens=False)["input_ids"][0] for w in SAY[lang])
    return float(last[yes] - last[no])


def source(rule, statements):
    """The statement of the text that the rule was copied from, or None when it is not from the text."""
    w = lambda s: set(re.findall(r"\w+", s.lower()))
    r = w(rule)
    score, s = max(((len(r & w(s)) / max(1, min(len(r), len(w(s)))), s) for s in statements), default=(0, None))
    return s if score >= 0.6 else None


def reply(q, rule, statements, tok, model, lang, by_code=False):
    """rule: what the model wrote for pick(q). by_code: only a verdict of the comparison counts. -> the reply, or None when the rule is not in the text or has nothing to compare with: then the question is answered like any other."""
    if not {v[:2] for v in values(rule)} <= {v[:2] for t in statements for v in values(t)}:
        return None  # the model made the number up
    clock, day = value(q)[0] == "clock", day_of(q, lang)
    hours = lambda t: sum(v[0] == "clock" for v in values(t))
    if clock and day is not None and day not in named_days(rule, day, lang):  # the hours of that day may stand in a sentence of their own
        rule = next((t for t in statements if hours(t) and day in named_days(t, day, lang) and day not in shut(t, lang)), rule)
    if clock and day is not None and (whole := source(rule, statements)) and hours(whole) > hours(rule) and day in named_days(whole, day, lang):
        rule = whole  # "You are open on Wednesdays until 7 pm" leaves out the hour of opening, which the same statement gives
    own, general = own_day(q, rule, lang)
    at = source(own or rule, statements)
    if at and own and not general and clock and len(_ends(q, own)) == 1 and re.search(r"\b(until|closes?|até|fecha(?:mos|m)?)\b", own.lower()):  # it closes at 8 pm: from when, a statement before it says
        before = [t for t in statements[:statements.index(at)][-3:] if hours(t)]
        if day is not None and (two := next((t for t in reversed(before) if hours(t) == 2), None)):
            rule = f"{two} {rule}"
        elif start := next((t for t in reversed(before) if hours(t) == 1 and re.search(r"\b(opens?|abr(?:e|imos|em))\b", t.lower()) and (day is None or not own_day(q, t, lang)[1])), None):
            if value(q)[1] < next(v[1] for v in values(start) if v[0] == "clock"):
                return QUOTE[lang].format(SAY[lang][1], start)
    said, (facts, verdict) = at, compare(q, rule, lang)
    if said is None or not facts or by_code and verdict is None:
        return None
    yes = verdict if verdict is not None else conclude(tok, model, q, rule, lang) > YES_AT
    return QUOTE[lang].format(SAY[lang][not yes], said)
