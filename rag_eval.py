import time
from load import load_pdf
from split import split_text
from embedding import build_vector_store
from ask import ask, llm

PDF_PATH = "/Users/mansabhatt/Desktop/Gen-AI/Python and Gen AI /Lecture 3/Sample.pdf/Study.pdf"

GOLDEN_SET = [
    (
        "What is the main subject of the study?",
        "The study examines the online food delivery industry, focusing on business models, consumer behaviour, operational challenges and future opportunities, with particular attention to India.",
        ["online food delivery", "business models", "consumer behaviour", "operational challenges", "future opportunities", "India"],
    ),
    (
        "What research approach does the paper use?",
        "It uses a descriptive secondary-research framework and illustrative analysis, while proposing areas for primary research.",
        ["descriptive", "secondary research", "illustrative analysis", "primary research"],
    ),
    (
        "Does the paper report original fieldwork?",
        "No. It is a sample paper intended to demonstrate structure, writing style and analytical approach, and it does not claim original fieldwork.",
        ["sample paper", "no original fieldwork"],
    ),
    (
        "How should illustrative numerical values and findings be treated?",
        "They are hypothetical and should not be cited as actual market statistics or as results from a real survey.",
        ["hypothetical", "not actual statistics", "not real survey results"],
    ),
    (
        "What is online food delivery as defined in the study?",
        "It is the digital ordering and fulfilment of prepared food through websites, mobile apps, telephone-enabled platforms or restaurant-owned channels.",
        ["digital ordering", "prepared food", "fulfilment", "websites", "mobile apps", "restaurant-owned channels"],
    ),
    (
        "How does an aggregator differ from a restaurant-led model?",
        "An aggregator provides the customer interface and coordinates participating restaurants and delivery partners. In a restaurant-led model, the restaurant manages ordering and delivery directly or through a third-party logistics provider.",
        ["customer interface", "coordinates restaurants", "delivery partners", "restaurant manages ordering and delivery"],
    ),
    (
        "What factors supported the development of food-tech platforms in India?",
        "The study identifies smartphone use, digital payments, urban lifestyles and demand for convenience as factors supporting development.",
        ["smartphone use", "digital payments", "urban lifestyles", "convenience"],
    ),
    (
        "Which groups form the core food delivery ecosystem?",
        "The ecosystem generally includes customers, restaurants, delivery partners, platform operators and payment/technology providers. Regulators, packaging suppliers and customer-support providers also influence it.",
        ["customers", "restaurants", "delivery partners", "platform operators", "payment and technology providers"],
    ),
    (
        "What is the broad objective of the study?",
        "The broad objective is to understand how online food delivery platforms create value and what conditions support sustainable operations.",
        ["create value", "sustainable operations"],
    ),
    (
        "What four research questions are proposed?",
        "They concern the value provided to customers and restaurant partners; factors shaping satisfaction and repeat usage; operational and financial factors affecting sustainability; and changes that could make the sector more responsible and resilient.",
        ["value", "satisfaction", "repeat usage", "operational and financial factors", "responsible", "resilient"],
    ),
    (
        "How does an aggregator model work, and what constraints does it face?",
        "It lists many restaurants and coordinates ordering and delivery. Its strengths include choice, shared discovery and network effects; constraints include commission pressure, service consistency and high competition.",
        ["lists many restaurants", "coordinates ordering and delivery", "choice", "network effects", "commission pressure", "competition"],
    ),
    (
        "What is a restaurant-owned ordering model?",
        "The restaurant accepts orders through its own channels. This supports a direct customer relationship and control over the brand experience, but customer acquisition and delivery infrastructure can be costly.",
        ["own channels", "direct customer relationship", "brand experience", "customer acquisition", "delivery infrastructure"],
    ),
    (
        "What does average order value (AOV) measure?",
        "AOV measures the average customer spend per order and helps assess revenue per transaction.",
        ["average customer spend", "per order", "revenue per transaction"],
    ),
    (
        "What does on-time delivery rate indicate?",
        "It is the share of orders delivered within the promised window and is used to track reliability.",
        ["share of orders", "promised window", "reliability"],
    ),
    (
        "What does repeat purchase rate indicate?",
        "It is the share of customers placing another order in a defined period and indicates retention and customer value.",
        ["share of customers", "another order", "defined period", "retention", "customer value"],
    ),
    (
        "How is contribution per order modelled?",
        "Contribution per order is modelled as platform revenue per order minus variable costs attributable to that order.",
        ["platform revenue per order", "minus", "variable costs"],
    ),
    (
        "What revenue sources and variable costs appear in the illustrative unit-economics framework?",
        "Revenue may include restaurant commissions, customer delivery or service fees, and promotional or advertising income. Variable costs may include delivery-partner payouts, payment processing, refunds, customer support and platform-funded discounts.",
        ["restaurant commissions", "delivery or service fees", "advertising income", "delivery-partner payouts", "payment processing", "refunds", "customer support", "platform-funded discounts"],
    ),
    (
        "Why can persistent discounting create a profitability challenge?",
        "Discounts may attract customers, but persistent price competition can reduce margins and make customer loyalty dependent on promotions. Sustainable growth requires balancing acquisition spending, retention, order density and contribution margin.",
        ["price competition", "reduce margins", "promotion-dependent loyalty", "acquisition spending", "retention", "order density", "contribution margin"],
    ),
    (
        "What concerns may restaurants have about platform relationships?",
        "Restaurants may be concerned about commission levels, control over customer data, ranking visibility and dependence on a small number of platforms.",
        ["commission levels", "customer data", "ranking visibility", "platform dependence"],
    ),
    (
        "What responsible practices are suggested for delivery-partner welfare and safety?",
        "The paper suggests transparent payout information, accessible grievance channels, safety education, appropriate insurance arrangements and realistic delivery estimates that do not reward unsafe behaviour.",
        ["transparent payouts", "grievance channels", "safety education", "insurance", "realistic delivery estimates"],
    ),
    (
        "Which privacy and security safeguards are mentioned?",
        "The safeguards include data minimisation, access controls, secure payments and transparent privacy notices.",
        ["data minimisation", "access controls", "secure payments", "privacy notices"],
    ),
    (
        "What supports long-term industry performance beyond rapid order growth?",
        "The conclusion highlights reliable fulfilment, clear pricing, strong partner relationships, responsible delivery practices and disciplined unit economics.",
        ["reliable fulfilment", "clear pricing", "partner relationships", "responsible delivery", "unit economics"],
    ),
    (
        "Which organisations are suggested as starting points for further research?",
        "The paper lists the Food and Agriculture Organization of the United Nations (FAO), the World Bank, the International Labour Organization (ILO), India's Ministry of Statistics and Programme Implementation, and the Food Safety and Standards Authority of India (FSSAI). It also suggests company annual reports, investor presentations, official policy documents and peer-reviewed journals.",
        ["FAO", "World Bank", "ILO", "Ministry of Statistics and Programme Implementation", "FSSAI", "annual reports", "peer-reviewed journals"],
    ),
    (
        "State the three example research hypotheses in the appendix.",
        "H1: Perceived delivery reliability is positively associated with customer satisfaction. H2: Perceived price transparency is positively associated with trust in a food delivery platform. H3: Customer satisfaction is positively associated with intention to reuse the platform.",
        ["H1 reliability and satisfaction", "H2 price transparency and trust", "H3 satisfaction and reuse intention"],
    ),
    (
        "Can this sample paper be cited as evidence for actual market-size claims?",
        "No. The paper says not to cite the sample paper as evidence for market-size claims. Researchers should consult current, verifiable sources and cite the exact documents or datasets used.",
        ["do not cite sample paper", "market-size claims", "current verifiable sources"],
    ),
]

store = build_vector_store(split_text(load_pdf(PDF_PATH)))

hits, rrs, grounded_list, correct_list, times = [], [], [], [], []

for question, reference, keyword in GOLDEN_SET:
    start = time.time()
    chunks = store.similarity_search(question, k=4)
    context = "\n\n".join(c.page_content for c in chunks)
    answer = ask(question, context)
    times.append(time.time() - start)
    rank = next((i for i, c in enumerate(chunks, 1) if any(k.lower() in c.page_content.lower() for k in keyword)), None)
    # rank = next((i for i, c in enumerate(chunks, 1) if keyword.lower() in c.page_content.lower()), None)
    hits.append(1 if rank else 0)
    rrs.append(1 / rank if rank else 0)

    grounded_list.append(llm.invoke(f"Context:\n{context}\nAnswer:\n{answer}\nIs the answer backed by the context? YES or NO.").content.strip().lower().startswith("yes"))
    correct_list.append(llm.invoke(f"Reference:\n{reference}\nAnswer:\n{answer}\nDo they match? YES or NO.").content.strip().lower().startswith("yes"))

n = len(GOLDEN_SET)
print("Hit@4:  ", sum(hits) / n)
print("MRR:    ", sum(rrs) / n)
print("Grounded:", sum(grounded_list) / n)
print("Correct: ", sum(correct_list) / n)
print("Avg cost/question (sec):", sum(times) / n)
print(f"Finished {len(hits)}/{len(GOLDEN_SET)}")