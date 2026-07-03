"""
disease_info.py

Static knowledge base for tomato leaf disease classes.
Each entry provides a description, symptoms, causes, prevention methods,
and recommended treatments, intended to accompany model predictions in the
Gradio UI.

This information is for general educational guidance only and should not
replace consultation with a local agricultural extension officer or
licensed plant pathologist for confirmed diagnosis and treatment.
"""

DISEASE_INFO = {
    "Tomato___Bacterial_spot": {
        "display_name": "Bacterial Spot",
        "is_healthy": False,
        "description": (
            "A bacterial disease caused by Xanthomonas species that affects "
            "leaves, stems, and fruit, causing significant yield loss in "
            "warm, humid climates."
        ),
        "symptoms": [
            "Small, water-soaked spots on leaves that turn dark brown to black",
            "Spots often have a yellow halo around them",
            "Lesions on fruit appear raised and scab-like",
            "Severe infections cause leaf drop (defoliation)",
        ],
        "causes": [
            "Xanthomonas campestris pv. vesicatoria bacteria",
            "Spread by splashing water, rain, and overhead irrigation",
            "Favored by warm temperatures (24-30°C) and high humidity",
            "Can survive in crop debris and on seed",
        ],
        "prevention": [
            "Use certified disease-free seeds and transplants",
            "Avoid overhead watering; use drip irrigation instead",
            "Practice crop rotation (2-3 years) away from solanaceous crops",
            "Remove and destroy infected plant debris after harvest",
            "Avoid working in fields when foliage is wet",
        ],
        "treatments": [
            "Apply copper-based bactericides preventively",
            "Use copper combined with mancozeb for improved efficacy",
            "Remove and destroy heavily infected plants",
            "Improve air circulation through proper plant spacing",
        ],
    },
    "Tomato___Early_blight": {
        "display_name": "Early Blight",
        "is_healthy": False,
        "description": (
            "A common fungal disease caused by Alternaria solani, typically "
            "affecting older, lower leaves first before progressing upward."
        ),
        "symptoms": [
            "Dark brown spots with concentric rings (target-board pattern)",
            "Yellowing of tissue surrounding the lesions",
            "Lesions first appear on older, lower leaves",
            "Stem lesions and fruit rot in advanced cases",
        ],
        "causes": [
            "Fungus Alternaria solani",
            "Favored by warm temperatures and alternating wet/dry conditions",
            "Spreads via wind, splashing water, and infected debris",
            "Plant stress (poor nutrition, drought) increases susceptibility",
        ],
        "prevention": [
            "Rotate crops with non-solanaceous plants for 2+ years",
            "Stake or cage plants to improve air circulation",
            "Mulch around the base to reduce soil splash onto leaves",
            "Avoid overhead irrigation; water at the base in the morning",
            "Remove lower infected leaves promptly",
        ],
        "treatments": [
            "Apply fungicides containing chlorothalonil, mancozeb, or copper",
            "Begin preventive fungicide applications before symptoms appear",
            "Remove and dispose of infected foliage away from the field",
            "Ensure balanced fertilization to reduce plant stress",
        ],
    },
    "Tomato___Late_blight": {
        "display_name": "Late Blight",
        "is_healthy": False,
        "description": (
            "A highly destructive disease caused by the oomycete Phytophthora "
            "infestans, capable of destroying entire fields within days under "
            "favorable conditions."
        ),
        "symptoms": [
            "Large, irregular, water-soaked greenish-black lesions on leaves",
            "White, fuzzy fungal growth on the underside of leaves in humid conditions",
            "Rapid wilting and collapse of foliage",
            "Firm, dark, greasy-looking lesions on fruit",
        ],
        "causes": [
            "Phytophthora infestans (oomycete pathogen)",
            "Favored by cool, wet, and humid weather",
            "Spreads rapidly via wind-blown spores over long distances",
            "Can overwinter in infected tubers and plant debris",
        ],
        "prevention": [
            "Plant resistant or tolerant varieties where available",
            "Ensure good field drainage and plant spacing for airflow",
            "Avoid overhead irrigation, especially in the evening",
            "Monitor local late blight forecasts and warnings",
            "Destroy volunteer tomato/potato plants and cull piles",
        ],
        "treatments": [
            "Apply protectant fungicides (chlorothalonil, mancozeb) before infection",
            "Use targeted fungicides (e.g., chlorothalonil + cymoxanil) once detected",
            "Remove and destroy infected plants immediately to limit spread",
            "Avoid working in wet fields to prevent further spore spread",
        ],
    },
    "Tomato___Leaf_Mold": {
        "display_name": "Leaf Mold",
        "is_healthy": False,
        "description": (
            "A fungal disease caused by Passalora fulva (formerly Fulvia "
            "fulva), most problematic in greenhouse production due to high "
            "humidity."
        ),
        "symptoms": [
            "Pale green to yellow spots on the upper leaf surface",
            "Olive-green to grayish-purple velvety mold on the underside of leaves",
            "Leaves curl, wither, and drop in severe cases",
            "Reduced fruit yield and quality under heavy infection",
        ],
        "causes": [
            "Fungus Passalora fulva",
            "High humidity (above 85%) and moderate temperatures favor disease",
            "Common in greenhouses and densely planted fields with poor ventilation",
            "Spreads via airborne spores",
        ],
        "prevention": [
            "Improve ventilation in greenhouses to reduce humidity",
            "Avoid leaf wetness by watering at the base",
            "Space plants adequately for airflow",
            "Use resistant tomato varieties when available",
            "Remove and destroy infected leaves promptly",
        ],
        "treatments": [
            "Apply fungicides such as chlorothalonil or copper-based products",
            "Reduce greenhouse humidity through venting and heating",
            "Prune lower leaves to improve air circulation",
            "Remove crop debris at the end of the season",
        ],
    },
    "Tomato___Septoria_leaf_spot": {
        "display_name": "Septoria Leaf Spot",
        "is_healthy": False,
        "description": (
            "A fungal disease caused by Septoria lycopersici that primarily "
            "affects foliage, causing defoliation that reduces yield and "
            "fruit quality."
        ),
        "symptoms": [
            "Small, circular spots with dark borders and light gray centers",
            "Tiny black fruiting bodies (pycnidia) visible in the center of spots",
            "Spots typically begin on lower, older leaves",
            "Severe infections cause significant leaf yellowing and drop",
        ],
        "causes": [
            "Fungus Septoria lycopersici",
            "Favored by warm, wet, humid weather",
            "Spreads via splashing water, wind, and contaminated tools",
            "Survives in plant debris and weeds between seasons",
        ],
        "prevention": [
            "Rotate crops away from tomatoes for at least one year",
            "Stake plants and mulch to reduce soil splash",
            "Avoid overhead irrigation",
            "Remove and destroy infected lower leaves early",
            "Sanitize tools between plants",
        ],
        "treatments": [
            "Apply fungicides containing chlorothalonil or copper",
            "Begin treatment at first sign of spots and repeat per label instructions",
            "Remove heavily infected foliage to slow spread",
            "Clear all plant debris after harvest",
        ],
    },
    "Tomato___Spider_mites Two-spotted_spider_mite": {
        "display_name": "Two-Spotted Spider Mite Damage",
        "is_healthy": False,
        "description": (
            "Damage caused by Tetranychus urticae, a tiny arachnid pest "
            "(not a disease pathogen) that feeds on leaf tissue, especially "
            "during hot, dry conditions."
        ),
        "symptoms": [
            "Fine yellow or white stippling/speckling on leaves",
            "Leaves may bronze, turn yellow, and dry out",
            "Fine silk webbing visible on the underside of leaves in heavy infestations",
            "Reduced plant vigor and lower fruit yield",
        ],
        "causes": [
            "Two-spotted spider mite (Tetranychus urticae) infestation",
            "Favored by hot, dry weather and drought-stressed plants",
            "Can spread rapidly from nearby infested plants or weeds",
            "Often worsened by excessive use of broad-spectrum insecticides killing natural predators",
        ],
        "prevention": [
            "Maintain adequate irrigation to avoid plant drought stress",
            "Encourage natural predators such as ladybugs and predatory mites",
            "Avoid excessive nitrogen fertilization",
            "Regularly inspect the underside of leaves for early signs",
            "Reduce dust and avoid unnecessary broad-spectrum insecticide use",
        ],
        "treatments": [
            "Apply miticides or insecticidal soap/horticultural oil",
            "Use a strong water spray to physically dislodge mites",
            "Introduce predatory mites as biological control",
            "Remove and destroy heavily infested leaves",
        ],
    },
    "Tomato___Target_Spot": {
        "display_name": "Target Spot",
        "is_healthy": False,
        "description": (
            "A fungal disease caused by Corynespora cassiicola that produces "
            "characteristic target-like lesions on leaves, stems, and fruit."
        ),
        "symptoms": [
            "Brown circular lesions with concentric rings, resembling a target",
            "Lesions can merge to form larger irregular patches",
            "Yellowing and premature dropping of affected leaves",
            "Sunken, dark lesions may also appear on fruit",
        ],
        "causes": [
            "Fungus Corynespora cassiicola",
            "Favored by warm temperatures and high humidity/leaf wetness",
            "Spreads via wind-blown spores and water splash",
            "Survives in crop debris between growing seasons",
        ],
        "prevention": [
            "Practice crop rotation with non-host crops",
            "Improve air circulation through proper spacing and pruning",
            "Avoid overhead irrigation; water at the base",
            "Remove and destroy infected plant debris",
        ],
        "treatments": [
            "Apply fungicides such as chlorothalonil or azoxystrobin",
            "Begin preventive applications in high-risk humid periods",
            "Remove severely infected leaves to reduce spore load",
            "Maintain field sanitation after harvest",
        ],
    },
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": {
        "display_name": "Tomato Yellow Leaf Curl Virus (TYLCV)",
        "is_healthy": False,
        "description": (
            "A viral disease transmitted by whiteflies (Bemisia tabaci) that "
            "causes severe stunting and yield loss, especially in warm "
            "climates."
        ),
        "symptoms": [
            "Upward curling and yellowing of leaf margins",
            "Severe stunting of plant growth",
            "Reduced leaf size and a bushy, compact appearance",
            "Significant reduction in flowering and fruit set",
        ],
        "causes": [
            "Tomato Yellow Leaf Curl Virus (Begomovirus)",
            "Transmitted exclusively by whitefly (Bemisia tabaci) vectors",
            "Spreads rapidly in warm climates with high whitefly populations",
            "No known means of mechanical or seed transmission",
        ],
        "prevention": [
            "Plant TYLCV-resistant or tolerant tomato varieties",
            "Use insect-proof nets or row covers to exclude whiteflies",
            "Control whitefly populations through integrated pest management",
            "Remove and destroy infected plants promptly to reduce virus reservoirs",
            "Avoid planting near heavily infested fields",
        ],
        "treatments": [
            "There is no cure for infected plants; focus shifts to vector control",
            "Apply insecticides or insecticidal soaps targeting whiteflies",
            "Use yellow sticky traps to monitor and reduce whitefly populations",
            "Remove infected plants to prevent further virus spread",
        ],
    },
    "Tomato___Tomato_mosaic_virus": {
        "display_name": "Tomato Mosaic Virus (ToMV)",
        "is_healthy": False,
        "description": (
            "A highly stable and easily transmitted viral disease that "
            "causes mottling, distortion, and stunted growth in tomato "
            "plants."
        ),
        "symptoms": [
            "Light and dark green mottled (mosaic) pattern on leaves",
            "Leaf distortion, curling, and fern-like narrowing",
            "Stunted plant growth and reduced fruit set",
            "Internal browning or uneven ripening of fruit in some cases",
        ],
        "causes": [
            "Tomato Mosaic Virus (Tobamovirus)",
            "Highly stable; spreads via contaminated tools, hands, and seed",
            "Can persist in soil and plant debris for extended periods",
            "Mechanical transmission through routine handling and pruning",
        ],
        "prevention": [
            "Use certified virus-free seed",
            "Disinfect tools and hands regularly when handling plants",
            "Avoid tobacco use near plants (tobacco can carry related viruses)",
            "Remove and destroy infected plants and debris",
            "Plant resistant varieties where available",
        ],
        "treatments": [
            "There is no chemical cure; infected plants should be removed",
            "Disinfect all tools with a bleach or detergent solution after use",
            "Wash hands thoroughly between handling plants",
            "Practice strict field sanitation to limit further spread",
        ],
    },
    "Tomato___healthy": {
        "display_name": "Healthy",
        "is_healthy": True,
        "description": (
            "The leaf shows no visible signs of disease, pest damage, or "
            "nutrient deficiency, indicating a healthy tomato plant."
        ),
        "symptoms": [
            "Uniform green coloration across the leaf surface",
            "No spots, lesions, mold, or discoloration",
            "Normal leaf shape with no curling or distortion",
            "Good overall plant vigor",
        ],
        "causes": [
            "Adequate water, light, and nutrition",
            "Absence of significant pest or pathogen pressure",
            "Favorable growing conditions",
        ],
        "prevention": [
            "Continue routine monitoring for early signs of pests or disease",
            "Maintain a consistent watering and fertilization schedule",
            "Practice good field/greenhouse sanitation",
            "Rotate crops to maintain soil health",
        ],
        "treatments": [
            "No treatment necessary",
            "Continue standard preventive crop management practices",
            "Periodically inspect plants to catch any issues early",
        ],
    },
}


def get_disease_info(class_name: str) -> dict:
    """
    Retrieve the disease information dictionary for a given class name.

    Falls back to a generic 'unknown' entry if the class name is not
    found, so the UI never crashes on a lookup miss.
    """
    return DISEASE_INFO.get(
        class_name,
        {
            "display_name": class_name,
            "is_healthy": False,
            "description": "No additional information is available for this class.",
            "symptoms": [],
            "causes": [],
            "prevention": [],
            "treatments": [],
        },
    )


def format_disease_info_markdown(class_name: str) -> str:
    """
    Format the disease information for a given class as a Markdown string,
    suitable for direct rendering inside a Gradio gr.Markdown component.
    """
    info = get_disease_info(class_name)

    if info["is_healthy"]:
        header = f"## ✅ {info['display_name']}"
    else:
        header = f"## ⚠️ {info['display_name']}"

    lines = [header, "", info["description"], ""]

    def _section(title: str, items: list, emoji: str) -> list:
        if not items:
            return []
        out = [f"### {emoji} {title}"]
        out.extend([f"- {item}" for item in items])
        out.append("")
        return out

    lines += _section("Symptoms", info["symptoms"], "🔍")
    lines += _section("Causes", info["causes"], "🧬")
    lines += _section("Prevention Methods", info["prevention"], "🛡️")
    lines += _section(
        "Healthy Maintenance Tips" if info["is_healthy"] else "Recommended Treatments",
        info["treatments"],
        "💡" if info["is_healthy"] else "🧪",
    )

    return "\n".join(lines)
