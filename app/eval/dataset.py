"""Labeled query set for evaluating retrieval against the sample corpus.

Each case maps a natural-language query to the chunk_id(s) that *should* be
retrieved. The sample corpus is one chunk per document, so relevance is one
chunk_id per query here — but `relevant` is a set so multi-chunk relevance works
unchanged on a larger corpus.

The set deliberately mixes three kinds of query:
  - semantic  : answerable by meaning, few shared words (favours dense)
  - lexical   : exact/rare terms (favours sparse/BM25)
  - adversarial: a distractor term pulls one retriever the wrong way, so fusion
                 and especially the cross-encoder have to earn their place.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class EvalCase:
    query: str
    relevant: set[str]
    kind: str = field(default="semantic")


CASES: list[EvalCase] = [
    # --- semantic: meaning matches, wording differs from the document ---
    EvalCase("how do plants turn sunlight into food", {"photosynthesis::0"}, "semantic"),
    EvalCase("a region of space that traps light forever", {"black_holes::0"}, "semantic"),
    EvalCase("ancient civilization famous for roads and aqueducts", {"roman_empire::0"}, "semantic"),
    EvalCase("the directory that turns website names into numeric addresses", {"dns::0"}, "semantic"),
    EvalCase("organelle that produces most of a cell's energy", {"mitochondria::0"}, "semantic"),
    EvalCase("the farthest planet, found by predicting its orbit", {"neptune::0"}, "semantic"),
    EvalCase("self-governing cities like Athens and Sparta", {"ancient_greece::0"}, "semantic"),
    # --- lexical: exact / rare terms the embedder may smooth over ---
    EvalCase("Calvin cycle chlorophyll thylakoid", {"photosynthesis::0"}, "lexical"),
    EvalCase("three-way handshake SYN ACK", {"tcp_protocol::0"}, "lexical"),
    EvalCase("pulsar neutron degeneracy pressure", {"neutron_stars::0"}, "lexical"),
    EvalCase("Maillard reaction first crack degassing", {"coffee_roasting::0"}, "lexical"),
    EvalCase("adenine thymine guanine cytosine double helix", {"dna::0"}, "lexical"),
    EvalCase("GET POST status code 404", {"http_protocol::0"}, "lexical"),
    # --- adversarial: confusable within a topic cluster, or a distractor term
    #     pulls one retriever the wrong way. This is where fusion + rerank earn it.
    # Both are transport protocols; "connectionless, no guarantees" is UDP, not TCP.
    EvalCase("connectionless protocol with no delivery guarantee", {"udp_protocol::0"}, "adversarial"),
    # Reverse of photosynthesis; shares glucose/ATP/oxygen vocabulary with it.
    EvalCase("breaking down glucose with oxygen to release ATP", {"cellular_respiration::0"}, "adversarial"),
    # A collapsed stellar core of neutrons — easily confused with a black hole.
    EvalCase("dense collapsed stellar core left after a supernova", {"neutron_stars::0"}, "adversarial"),
    # "espresso" pulls dense to coffee; the query is really about TCP's guarantees.
    EvalCase("reliable ordered delivery of espresso", {"tcp_protocol::0"}, "adversarial"),
    # "1453" lexically screams Rome/Byzantium; the meaning is gravity/black holes.
    EvalCase("gravitational collapse in the year 1453", {"black_holes::0"}, "adversarial"),
    # Espresso drink defined by its thick foam cap — vs a plain shot or a latte.
    EvalCase("espresso drink with equal parts steamed milk and thick foam", {"cappuccino::0"}, "adversarial"),
    # Eastern empire surviving to 1453 — Byzantine, not the (western) Roman doc.
    EvalCase("eastern empire that endured until Constantinople fell", {"byzantine_empire::0"}, "adversarial"),
]
