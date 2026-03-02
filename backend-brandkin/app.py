import os
import json
import requests
import uuid
from typing import Optional, Literal, List
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ValidationError
from dotenv import load_dotenv

load_dotenv()

app = FastAPI()

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY")

# ===============================
# ENUM TYPES
# ===============================

GenerationType = Literal['mascot_only', 'avatar_only', 'both']
BrandTone = Literal['Playful', 'Professional', 'Mystic', 'Bold']


# ===============================
# REQUEST MODELS
# ===============================

class BrandDNA(BaseModel):
    businessName: str
    industry: str
    brandTone: BrandTone
    primaryColor: str
    targetAudience: str
    specialNotes: Optional[str] = None
    generationType: GenerationType


class FeedbackRequest(BaseModel):
    projectId: str
    feedback: str
    type: Literal['mascot', 'avatar', 'both']
    currentPrompt: Optional[str] = None


class PosePackRequest(BaseModel):
    projectId: str
    selectedMascotId: Optional[str] = None
    selectedAvatarId: Optional[str] = None
    mascotPrompt: Optional[str] = None
    avatarPrompt: Optional[str] = None


# ===============================
# RESPONSE MODELS
# ===============================

class ImageOption(BaseModel):
    id: str
    imageUrl: str
    seed: int
    prompt: str
    type: Literal['mascot', 'avatar']


class BrandInitResponse(BaseModel):
    projectId: str
    mascotOptions: List[ImageOption] = []
    avatarOptions: List[ImageOption] = []
    brandStory: str
    primaryColorHex: str
    mascotPrompt: Optional[str] = None
    avatarPrompt: Optional[str] = None


class PosePackResponse(BaseModel):
    projectId: str
    mascotPoses: List[ImageOption] = []
    avatarPoses: List[ImageOption] = []


# ===============================
# IN-MEMORY STORAGE (Replace with DB in production)
# ===============================

sessions = {}  # project_id -> session data


# ===============================
# TEXT GENERATION (QWEN)
# ===============================

def call_qwen(system_prompt: str, user_prompt: str) -> str:
    url = "https://dashscope-intl.aliyuncs.com/api/v1/services/aigc/text-generation/generation"

    headers = {
        "Authorization": f"Bearer {DASHSCOPE_API_KEY}",
        "Content-Type": "application/json"
    }

    payload = {
        "model": "qwen-max",
        "input": {
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ]
        },
        "parameters": {
            "temperature": 0.4,
            "top_p": 0.8
        }
    }

    response = requests.post(url, headers=headers, json=payload, timeout=30)
    response.raise_for_status()
    result = response.json()

    return result["output"]["text"]


def generate_brand_identity(system_prompt: str, user_prompt: str) -> dict:
    """Generate brand identity and return parsed JSON dict"""
    for attempt in range(3):
        raw_text = call_qwen(system_prompt, user_prompt)

        try:
            parsed = json.loads(raw_text)
            return parsed
        except (json.JSONDecodeError, ValidationError):
            continue

    raise Exception("Qwen failed to return valid JSON after 3 attempts")


# ===============================
# IMAGE GENERATION (Using DashScope SDK)
# ===============================

import dashscope
from dashscope import ImageSynthesis
import random

def generate_image(prompt: str, seed: Optional[int] = None) -> str:
    """Generate image using DashScope SDK"""
    dashscope.api_key = DASHSCOPE_API_KEY
    # Set base URL for Singapore region
    dashscope.base_http_api_url = "https://dashscope-intl.aliyuncs.com/api/v1"
    
    # Generate random seed if not provided
    if seed is None:
        seed = random.randint(1, 1000000)
    
    # Try wan2.2-t2i-flash model for text-to-image (Singapore region)
    rsp = ImageSynthesis.call(
        model="wan2.2-t2i-flash",
        prompt=prompt,
        n=1,
        seed=seed
    )
    
    print(f"Image generation response: {rsp}")
    
    if rsp.status_code == 200:
        # For synchronous response
        if rsp.output and rsp.output.results:
            return rsp.output.results[0].url
        else:
            raise Exception(f"No results in response: {rsp}")
    else:
        raise Exception(f"Image generation failed: {rsp.message}")


def generate_multiple_images(prompt: str, count: int, image_type: Literal['mascot', 'avatar']) -> List[ImageOption]:
    """Generate multiple image variations"""
    options = []
    for i in range(count):
        seed = random.randint(1, 1000000)
        try:
            image_url = generate_image(prompt, seed)
            option = ImageOption(
                id=f"{image_type}-{uuid.uuid4().hex[:8]}",
                imageUrl=image_url,
                seed=seed,
                prompt=prompt,
                type=image_type
            )
            options.append(option)
        except Exception as e:
            print(f"Failed to generate {image_type} image {i+1}: {e}")
            # Continue with other images even if one fails
    return options


def generate_pose_variations(prompt: str, count: int, image_type: Literal['mascot', 'avatar']) -> List[ImageOption]:
    """Generate pose variations for selected image"""
    poses = [
        "standing confidently with arms crossed",
        "waving hello with a friendly smile",
        "giving thumbs up",
        "holding a laptop and pointing at screen",
        "thinking with hand on chin",
        "celebrating with arms raised"
    ]
    
    options = []
    for i in range(min(count, len(poses))):
        # Modify prompt to include pose
        pose_prompt = f"{prompt}, {poses[i]}, different pose, same character design"
        seed = random.randint(1, 1000000)
        try:
            image_url = generate_image(pose_prompt, seed)
            option = ImageOption(
                id=f"{image_type}-pose-{uuid.uuid4().hex[:8]}",
                imageUrl=image_url,
                seed=seed,
                prompt=pose_prompt,
                type=image_type
            )
            options.append(option)
        except Exception as e:
            print(f"Failed to generate {image_type} pose {i+1}: {e}")
    return options

# ===============================
# API ENDPOINTS
# ===============================

@app.get("/test-image")
def test_image():
    return generate_image("Generate an image of a cute owl wizard mascot in 3D style. The owl should have big round eyes, wear a pointed wizard hat with stars, hold a magic wand, and have a friendly, magical appearance with soft feathers and warm colors.")


@app.post("/v1/project/init", response_model=BrandInitResponse)
def init_project(data: BrandDNA):
    """Initialize project: generate prompts and create initial images"""
    if not DASHSCOPE_API_KEY:
        raise HTTPException(status_code=500, detail="DASHSCOPE_API_KEY not set")

    project_id = str(uuid.uuid4())

    system_prompt = """
You are a JSON generator.

You MUST return STRICT valid JSON only.

Rules:
- No markdown
- No explanation
- No backticks
- No comments
- No extra text
- Output must be valid JSON object
"""

    user_prompt = f"""
Generate structured brand identity for:

Business Name: {data.businessName}
Industry: {data.industry}
Brand Tone: {data.brandTone}
Primary Color: {data.primaryColor}
Target Audience: {data.targetAudience}
Special Notes: {data.specialNotes or "None"}

Generation Type: {data.generationType}

Return JSON format:

{{
  "mascot_prompt": "...",
  "avatar_prompt": "...",
  "brand_story": "...",
  "primary_color_hex": "{data.primaryColor}"
}}

Rules:
- If generationType is mascot_only → avatar_prompt must be null
- If generationType is avatar_only → mascot_prompt must be null
- If generationType is both → fill both
- mascot_prompt should be detailed image generation prompt for a brand mascot character
- avatar_prompt should be detailed image generation prompt for a brand avatar/character
- brand_story should be a compelling 2-3 sentence brand narrative
"""

    try:
        result = generate_brand_identity(system_prompt, user_prompt)

        mascot_options = []
        avatar_options = []
        mascot_prompt = result.get("mascot_prompt")
        avatar_prompt = result.get("avatar_prompt")

        # Generate images based on generation type
        if data.generationType == "mascot_only" and mascot_prompt:
            mascot_options = generate_multiple_images(mascot_prompt, 3, "mascot")
        elif data.generationType == "avatar_only" and avatar_prompt:
            avatar_options = generate_multiple_images(avatar_prompt, 3, "avatar")
        elif data.generationType == "both":
            if mascot_prompt:
                mascot_options = generate_multiple_images(mascot_prompt, 2, "mascot")
            if avatar_prompt:
                avatar_options = generate_multiple_images(avatar_prompt, 2, "avatar")

        # Store session data
        sessions[project_id] = {
            "brandDNA": data.dict(),
            "mascotPrompt": mascot_prompt,
            "avatarPrompt": avatar_prompt,
            "mascotOptions": [opt.dict() for opt in mascot_options],
            "avatarOptions": [opt.dict() for opt in avatar_options],
            "feedbackHistory": []
        }

        response = BrandInitResponse(
            projectId=project_id,
            mascotOptions=mascot_options,
            avatarOptions=avatar_options,
            brandStory=result.get("brand_story", ""),
            primaryColorHex=result.get("primary_color_hex", data.primaryColor),
            mascotPrompt=mascot_prompt,
            avatarPrompt=avatar_prompt
        )

        return response

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/v1/project/{project_id}/regenerate", response_model=BrandInitResponse)
def regenerate_images(project_id: str, request: FeedbackRequest):
    """Regenerate images based on user feedback"""
    if project_id not in sessions:
        raise HTTPException(status_code=404, detail="Project not found")

    session = sessions[project_id]
    
    # Store feedback
    session["feedbackHistory"].append(request.feedback)

    # Modify prompts based on feedback
    feedback_context = f" Previous feedback to incorporate: {request.feedback}"
    
    mascot_options = []
    avatar_options = []

    if request.type in ["mascot", "both"] and session.get("mascotPrompt"):
        modified_prompt = session["mascotPrompt"] + feedback_context
        count = 3 if request.type == "mascot_only" else 2
        mascot_options = generate_multiple_images(modified_prompt, count, "mascot")
        # Update stored options
        session["mascotOptions"] = [opt.dict() for opt in mascot_options]

    if request.type in ["avatar", "both"] and session.get("avatarPrompt"):
        modified_prompt = session["avatarPrompt"] + feedback_context
        count = 3 if request.type == "avatar_only" else 2
        avatar_options = generate_multiple_images(modified_prompt, count, "avatar")
        # Update stored options
        session["avatarOptions"] = [opt.dict() for opt in avatar_options]

    return BrandInitResponse(
        projectId=project_id,
        mascotOptions=mascot_options,
        avatarOptions=avatar_options,
        brandStory=session["brandDNA"].get("specialNotes", ""),
        primaryColorHex=session["brandDNA"].get("primaryColor", "#8B5CF6"),
        mascotPrompt=session.get("mascotPrompt"),
        avatarPrompt=session.get("avatarPrompt")
    )


@app.post("/v1/project/{project_id}/pose-pack", response_model=PosePackResponse)
def generate_pose_pack_endpoint(project_id: str, request: PosePackRequest):
    """Generate pose pack for selected images"""
    if project_id not in sessions:
        raise HTTPException(status_code=404, detail="Project not found")

    session = sessions[project_id]
    generation_type = session["brandDNA"].get("generationType", "both")

    mascot_poses = []
    avatar_poses = []

    # Determine pose counts based on generation type
    if generation_type == "mascot_only":
        mascot_count = 6
        avatar_count = 0
    elif generation_type == "avatar_only":
        mascot_count = 0
        avatar_count = 6
    else:  # both
        mascot_count = 4
        avatar_count = 2

    # Generate mascot poses
    if mascot_count > 0 and request.mascotPrompt:
        mascot_poses = generate_pose_variations(request.mascotPrompt, mascot_count, "mascot")

    # Generate avatar poses
    if avatar_count > 0 and request.avatarPrompt:
        avatar_poses = generate_pose_variations(request.avatarPrompt, avatar_count, "avatar")

    # Store pose pack in session
    session["posePack"] = {
        "mascotPoses": [opt.dict() for opt in mascot_poses],
        "avatarPoses": [opt.dict() for opt in avatar_poses]
    }

    return PosePackResponse(
        projectId=project_id,
        mascotPoses=mascot_poses,
        avatarPoses=avatar_poses
    )

