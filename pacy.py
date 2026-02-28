import re
import json
import string
from collections import defaultdict
from typing import List, Dict, Tuple, Optional


class SRSPreprocessor:

    SECTION_HEADERS = re.compile(
        r'^(use case|functional requirement|actor|class|entity|relationship|'
        r'module|component|system|subsystem|interface|database|service)',
        re.IGNORECASE | re.MULTILINE
    )

    def preprocess(self, raw_text: str) -> Dict:
        text = self._clean(raw_text)
        sentences = self._sentence_tokenize(text)
        sections  = self._split_sections(text)
        return {
            "cleaned_text": text,
            "sentences": sentences,
            "sections": sections,
            "word_count": len(text.split()),
            "sentence_count": len(sentences),
        }

    def _clean(self, text: str) -> str:
        text = re.sub(r'\r\n', '\n', text)
        text = re.sub(r'[ \t]+', ' ', text)
        text = re.sub(r'\n{3,}', '\n\n', text)
        return text.strip()

    def _sentence_tokenize(self, text: str) -> List[str]:
        parts = re.split(r'(?<=[.!?])\s+(?=[A-Z])', text)
        return [s.strip() for s in parts if len(s.strip()) > 5]

    def _split_sections(self, text: str) -> Dict[str, str]:
        sections = {}
        current = "general"
        buf = []
        for line in text.splitlines():
            if self.SECTION_HEADERS.match(line.strip()):
                sections[current] = '\n'.join(buf).strip()
                current = line.strip().lower()
                buf = []
            else:
                buf.append(line)
        sections[current] = '\n'.join(buf).strip()
        return sections


class SyntacticSemanticAnalyser:

    STOP_NOUNS = {
        'system', 'user', 'data', 'information', 'process', 'the', 'a',
        'requirements', 'requirement', 'function', 'feature', 'ability',
        'functionality', 'way', 'manner', 'list', 'set', 'type', 'kind',
        'number', 'time', 'date', 'value', 'item', 'result', 'way', 'case',
        'example', 'level', 'part', 'section', 'version', 'step', 'method',
    }

    HAS_VERBS     = r'\b(has|have|contains?|includes?|consists? of|owns?|holds?|stores?|maintains?)\b'
    IS_VERBS      = r'\b(is a|are a|is an|extends?|inherits? from|is subclass of|specializes?)\b'
    USES_VERBS    = r'\b(uses?|utilizes?|employs?|calls?|invokes?|accesses?|depends? on|requires?)\b'
    CREATES_VERBS = r'\b(creates?|generates?|produces?|makes?|builds?|instantiates?)\b'
    MANAGES_VERBS = r'\b(manages?|controls?|handles?|processes?|administers?|supervises?)\b'

    ACTOR_CUES = re.compile(
        r'\b(admin(?:istrator)?|manager|user|customer|client|employee|staff|'
        r'operator|supervisor|developer|guest|visitor|member|buyer|seller|'
        r'supplier|vendor|owner|driver|passenger|student|teacher|doctor|'
        r'nurse|patient|cashier|agent|officer)\b',
        re.IGNORECASE
    )

    def analyse(self, preprocessed: Dict) -> Dict:
        sentences = preprocessed['sentences']
        nouns     = self._extract_nouns(preprocessed['cleaned_text'])
        actors    = self._extract_actors(preprocessed['cleaned_text'])
        methods   = self._extract_methods(sentences)
        raw_rels  = self._extract_raw_relationships(sentences)
        return {
            "candidate_nouns": nouns,
            "candidate_actors": actors,
            "candidate_methods": methods,
            "raw_relationships": raw_rels,
            "sentences": sentences,
        }

    def _extract_nouns(self, text: str) -> List[str]:
        caps  = re.findall(r'\b([A-Z][a-z]{2,}(?:\s[A-Z][a-z]{2,})*)\b', text)
        camel = re.findall(r'\b([A-Z][a-z]+[A-Z][a-zA-Z]+)\b', text)
        art   = re.findall(r'\b(?:the|a|an)\s+([a-z]{4,})\b', text, re.IGNORECASE)
        combined = set()
        for n in caps + camel:
            clean = n.strip()
            if clean.lower() not in self.STOP_NOUNS and len(clean) > 2:
                combined.add(clean)
        for n in art:
            clean = n.strip().title()
            if clean.lower() not in self.STOP_NOUNS and len(clean) > 3:
                combined.add(clean)
        return sorted(combined)

    def _extract_actors(self, text: str) -> List[str]:
        matches = self.ACTOR_CUES.findall(text)
        return sorted(set(m.strip().title() for m in matches))

    def _extract_methods(self, sentences: List[str]) -> List[Dict]:
        methods = []
        action_verbs = re.compile(
            r'\b(login|logout|register|search|view|create|update|delete|add|'
            r'remove|edit|submit|cancel|approve|reject|send|receive|upload|'
            r'download|generate|calculate|validate|authenticate|authorize|'
            r'manage|process|handle|display|show|list|retrieve|fetch|save|'
            r'store|load|export|import|report|notify|pay|checkout|order|'
            r'book|reserve|confirm|track|monitor|analyse|filter|sort)\b',
            re.IGNORECASE
        )
        for sent in sentences:
            for v in action_verbs.findall(sent):
                methods.append({"verb": v.lower(), "context": sent[:120]})
        seen, unique = set(), []
        for m in methods:
            if m['verb'] not in seen:
                seen.add(m['verb'])
                unique.append(m)
        return unique

    def _extract_raw_relationships(self, sentences: List[str]) -> List[Dict]:
        rels = []
        patterns = [
            ('aggregation', self.HAS_VERBS),
            ('inheritance', self.IS_VERBS),
            ('dependency',  self.USES_VERBS),
            ('association', self.CREATES_VERBS),
            ('association', self.MANAGES_VERBS),
        ]
        noun_pat = re.compile(r'\b([A-Z][a-z]+(?:\s[A-Z][a-z]+)*|[A-Z]{2,})\b')
        for sent in sentences:
            for rel_type, pattern in patterns:
                if re.search(pattern, sent, re.IGNORECASE):
                    nouns_found = [n for n in noun_pat.findall(sent)
                                   if n.lower() not in self.STOP_NOUNS]
                    if len(nouns_found) >= 2:
                        rels.append({
                            "source": nouns_found[0],
                            "target": nouns_found[1],
                            "type": rel_type,
                            "sentence": sent[:150],
                        })
        return rels


class UMLComponentIdentifier:

    def identify(self, analysis: Dict) -> Dict:
        classes       = self._build_classes(analysis)
        actors        = self._build_actors(analysis)
        use_cases     = self._build_use_cases(analysis)
        relationships = self._classify_relationships(analysis['raw_relationships'], classes)
        return {
            "classes": classes,
            "actors": actors,
            "use_cases": use_cases,
            "relationships": relationships,
        }

    def _build_classes(self, analysis: Dict) -> List[Dict]:
        classes = []
        actor_names = {a.lower() for a in analysis['candidate_actors']}
        method_map = defaultdict(list)
        for m in analysis['candidate_methods']:
            ctx = m['context'].lower()
            for noun in analysis['candidate_nouns']:
                if noun.lower() in ctx:
                    method_map[noun].append(m['verb'] + "()")
        for noun in analysis['candidate_nouns']:
            if noun.lower() in actor_names:
                continue
            methods = list(set(method_map.get(noun, [])))
            confidence = self._class_confidence(noun, methods, analysis)
            if confidence >= 0.35:
                classes.append({
                    "name": noun.replace(' ', ''),
                    "attributes": self._infer_attributes(noun),
                    "methods": methods[:6],
                    "confidence": round(confidence, 2),
                    "stereotype": self._detect_stereotype(noun),
                })
        return sorted(classes, key=lambda c: -c['confidence'])[:15]

    def _build_actors(self, analysis: Dict) -> List[Dict]:
        return [{"name": actor, "confidence": 0.90, "type": "actor"}
                for actor in analysis['candidate_actors']]

    def _build_use_cases(self, analysis: Dict) -> List[Dict]:
        use_cases, seen = [], set()
        for m in analysis['candidate_methods']:
            label = (m['verb'].capitalize() + " " + self._guess_object(m['context'])).strip()
            if label not in seen:
                seen.add(label)
                use_cases.append({
                    "name": label,
                    "confidence": 0.75,
                    "description": m['context'][:100],
                })
        return use_cases[:12]

    def _classify_relationships(self, raw_rels: List[Dict], classes: List[Dict]) -> List[Dict]:
        class_names = {c['name'].lower() for c in classes}
        classified = []
        for r in raw_rels:
            src = r['source'].replace(' ', '')
            tgt = r['target'].replace(' ', '')
            if src == tgt:
                continue
            confidence = 0.85 if (src.lower() in class_names and tgt.lower() in class_names) else 0.65
            classified.append({
                "source": src,
                "target": tgt,
                "type": r['type'],
                "confidence": round(confidence, 2),
                "label": self._rel_label(r['type']),
                "sentence": r.get('sentence', ''),
            })
        seen, unique = set(), []
        for r in classified:
            key = (r['source'], r['target'], r['type'])
            if key not in seen:
                seen.add(key)
                unique.append(r)
        return unique

    def _class_confidence(self, noun: str, methods: List[str], analysis: Dict) -> float:
        score = 0.4
        if len(methods) > 0: score += 0.15
        if len(methods) > 2: score += 0.10
        for r in analysis['raw_relationships']:
            if noun in (r['source'], r['target']):
                score += 0.12
                break
        if re.match(r'^[A-Z][a-z]+[A-Z]', noun):
            score += 0.10
        return min(score, 0.99)

    def _infer_attributes(self, noun: str) -> List[str]:
        defaults = {
            'user':     ['userId: int', 'name: str', 'email: str', 'password: str'],
            'product':  ['productId: int', 'name: str', 'price: float', 'stock: int'],
            'order':    ['orderId: int', 'date: datetime', 'status: str', 'total: float'],
            'customer': ['customerId: int', 'name: str', 'phone: str', 'address: str'],
            'payment':  ['paymentId: int', 'amount: float', 'method: str', 'status: str'],
            'report':   ['reportId: int', 'title: str', 'createdAt: datetime'],
            'account':  ['accountId: int', 'balance: float', 'type: str'],
        }
        key = noun.lower()
        for k, attrs in defaults.items():
            if k in key:
                return attrs
        return [noun.lower() + 'Id: int', 'name: str', 'createdAt: datetime']

    def _detect_stereotype(self, noun: str) -> Optional[str]:
        n = noun.lower()
        if any(x in n for x in ['controller', 'handler', 'manager']):
            return 'control'
        if any(x in n for x in ['view', 'page', 'screen', 'form', 'ui']):
            return 'boundary'
        if any(x in n for x in ['db', 'dao', 'repository', 'store']):
            return 'entity'
        return None

    def _rel_label(self, rel_type: str) -> str:
        return {'aggregation': 'has', 'inheritance': 'extends',
                'dependency': 'uses', 'association': 'creates'}.get(rel_type, 'relates to')

    def _guess_object(self, context: str) -> str:
        nouns = re.findall(r'\b([A-Z][a-z]{3,})\b', context)
        return nouns[0] if nouns else ""


class PlantUMLGenerator:

    def generate_class_diagram(self, components: Dict) -> str:
        lines = ["@startuml", "skinparam classAttributeIconSize 0",
                 "skinparam backgroundColor #FAFAFA",
                 "skinparam class {", "  BackgroundColor #EEF2FF",
                 "  BorderColor #6366F1", "  ArrowColor #6366F1", "}", ""]
        for cls in components['classes']:
            stereo = f" <<{cls['stereotype']}>>" if cls.get('stereotype') else ""
            lines.append(f"class {cls['name']}{stereo} {{")
            for attr in cls.get('attributes', []):
                lines.append(f"  -{attr}")
            if cls.get('methods'):
                lines.append("  --")
                for m in cls['methods']:
                    lines.append(f"  +{m}")
            lines.append("}")
            lines.append("")
        for rel in components['relationships']:
            arrow = self._arrow(rel['type'])
            label = f' : "{rel["label"]}"' if rel.get('label') else ''
            lines.append(f"{rel['source']} {arrow} {rel['target']}{label}")
        lines.append("")
        lines.append("@enduml")
        return '\n'.join(lines)

    def generate_use_case_diagram(self, components: Dict) -> str:
        lines = ["@startuml", "left to right direction",
                 "skinparam actorStyle awesome",
                 "skinparam usecase {", "  BackgroundColor #EEF2FF",
                 "  BorderColor #6366F1", "}", ""]
        for actor in components['actors']:
            lines.append(f'actor "{actor["name"]}" as {actor["name"].replace(" ", "")}')
        lines.append("")
        lines.append("rectangle System {")
        for uc in components['use_cases']:
            safe = re.sub(r'[^A-Za-z0-9]', '', uc['name'])
            lines.append(f'  usecase "{uc["name"]}" as {safe}')
        lines.append("}")
        if components['actors'] and components['use_cases']:
            actor_id = components['actors'][0]['name'].replace(' ', '')
            for uc in components['use_cases']:
                safe = re.sub(r'[^A-Za-z0-9]', '', uc['name'])
                lines.append(f"{actor_id} --> {safe}")
        lines.append("")
        lines.append("@enduml")
        return '\n'.join(lines)

    def _arrow(self, rel_type: str) -> str:
        return {'inheritance': '--|>', 'aggregation': 'o--', 'composition': '*--',
                'dependency': '..', 'association': '--'}.get(rel_type, '-->')


class XMLGenerator:

    def generate(self, components: Dict) -> str:
        lines = [
            '<?xml version="1.0" encoding="UTF-8"?>',
            '<xmi:XMI xmlns:xmi="http://www.omg.org/XMI" xmlns:uml="http://www.eclipse.org/uml2/5.0.0/UML">',
            '  <uml:Model name="GeneratedModel">',
        ]
        for cls in components['classes']:
            lines.append(f'    <packagedElement xmi:type="uml:Class" name="{cls["name"]}"'
                         f' confidence="{cls["confidence"]}">')
            for attr in cls.get('attributes', []):
                name  = attr.split(':')[0].strip().lstrip('-')
                type_ = attr.split(':')[1].strip() if ':' in attr else 'String'
                lines.append(f'      <ownedAttribute name="{name}" type="{type_}"/>')
            for m in cls.get('methods', []):
                lines.append(f'      <ownedOperation name="{m.rstrip("()")}"/>')
            lines.append('    </packagedElement>')
        for actor in components['actors']:
            lines.append(f'    <packagedElement xmi:type="uml:Actor" name="{actor["name"]}"/>')
        for rel in components['relationships']:
            lines.append(
                f'    <packagedElement xmi:type="uml:{rel["type"].capitalize()}"'
                f' source="{rel["source"]}" target="{rel["target"]}"'
                f' confidence="{rel["confidence"]}"/>'
            )
        lines.append('  </uml:Model>')
        lines.append('</xmi:XMI>')
        return '\n'.join(lines)


class CorrectionEngine:

    def apply_corrections(self, components: Dict, corrections: List[Dict]) -> Dict:
        import copy
        result = copy.deepcopy(components)
        for corr in corrections:
            action = corr.get('action')
            target = corr.get('target_type')
            name   = corr.get('name')
            if action == 'delete':
                result[target + 's'] = [x for x in result.get(target + 's', [])
                                         if x.get('name') != name]
            elif action == 'rename':
                for item in result.get(target + 's', []):
                    if item.get('name') == name:
                        item['name'] = corr.get('new_name', name)
                        item['confidence'] = 1.0
            elif action == 'add_class':
                result['classes'].append({
                    "name": name,
                    "attributes": corr.get('attributes', []),
                    "methods": corr.get('methods', []),
                    "confidence": 1.0,
                    "stereotype": corr.get('stereotype'),
                })
            elif action == 'add_relationship':
                result['relationships'].append({
                    "source": corr.get('source'),
                    "target": corr.get('target'),
                    "type": corr.get('rel_type', 'association'),
                    "confidence": 1.0,
                    "label": corr.get('label', ''),
                })
            elif action == 'set_confidence':
                for lst in result.values():
                    if isinstance(lst, list):
                        for item in lst:
                            if item.get('name') == name:
                                item['confidence'] = float(corr.get('confidence', 1.0))
        return result


class UMLGeneratorPipeline:

    def __init__(self):
        self.preprocessor = SRSPreprocessor()
        self.analyser     = SyntacticSemanticAnalyser()
        self.identifier   = UMLComponentIdentifier()
        self.plantuml_gen = PlantUMLGenerator()
        self.xml_gen      = XMLGenerator()
        self.corrector    = CorrectionEngine()

    def run(self, srs_text: str, corrections: Optional[List[Dict]] = None) -> Dict:
        preprocessed = self.preprocessor.preprocess(srs_text)
        analysis     = self.analyser.analyse(preprocessed)
        components   = self.identifier.identify(analysis)

        if corrections:
            components = self.corrector.apply_corrections(components, corrections)

        class_diagram   = self.plantuml_gen.generate_class_diagram(components)
        usecase_diagram = self.plantuml_gen.generate_use_case_diagram(components)
        xml_output      = self.xml_gen.generate(components)
        avg_conf        = self._avg_confidence(components)

        return {
            "components": components,
            "plantuml_class": class_diagram,
            "plantuml_usecase": usecase_diagram,
            "xml": xml_output,
            "stats": {
                "classes_found": len(components['classes']),
                "actors_found": len(components['actors']),
                "use_cases_found": len(components['use_cases']),
                "relationships_found": len(components['relationships']),
                "avg_confidence": round(avg_conf, 2),
                "word_count": preprocessed['word_count'],
                "sentences_analysed": preprocessed['sentence_count'],
            }
        }

    def _avg_confidence(self, components: Dict) -> float:
        all_scores = []
        for lst in components.values():
            if isinstance(lst, list):
                all_scores += [x['confidence'] for x in lst if 'confidence' in x]
        return sum(all_scores) / len(all_scores) if all_scores else 0.0


if __name__ == "__main__":
    SAMPLE_SRS = (
        "The Online Shopping System allows customers to browse products, "
        "add items to their shopping cart, and place orders. "
        "The primary actors are: Customer, Admin, and Payment Gateway. "
        "The Customer can register and login to the system. "
        "The Customer can search for products and view product details. "
        "The Customer can add products to the ShoppingCart and checkout. "
        "The Admin can manage products, categories, and user accounts. "
        "The Admin can generate sales reports. "
        "The Customer has a ShoppingCart that contains multiple OrderItems. "
        "An Order is created when the Customer submits the cart. "
        "The Order contains OrderItems and is associated with a Payment. "
        "Product is a subclass of Inventory. "
        "The PaymentService uses the PaymentGateway to process transactions. "
        "Customer creates Order. Order has OrderItems. Payment uses PaymentGateway."
    )

    pipeline = UMLGeneratorPipeline()
    result   = pipeline.run(SAMPLE_SRS)

    print("=" * 60)
    print("STATS:", json.dumps(result['stats'], indent=2))
    print("\n--- CLASSES ---")
    for c in result['components']['classes']:
        print(f"  {c['name']} (conf={c['confidence']}) methods={c['methods']}")
    print("\n--- ACTORS ---")
    for a in result['components']['actors']:
        print(f"  {a['name']}")
    print("\n--- USE CASES ---")
    for uc in result['components']['use_cases']:
        print(f"  {uc['name']}")
    print("\n--- RELATIONSHIPS ---")
    for r in result['components']['relationships']:
        print(f"  {r['source']} --[{r['type']}]--> {r['target']} (conf={r['confidence']})")
    print("\n--- PlantUML (Class) ---")
    print(result['plantuml_class'])