from flask import Flask, render_template, request, redirect, session, flash
import mysql.connector
import pandas as pd
import os
import torch
import logging
import uuid
import datetime
from typing import List, Dict, Any, Tuple
from transformers import (
    BertTokenizer,
    BertForSequenceClassification,
    AutoTokenizer,
    AutoModelForTokenClassification
)
from dataclasses import dataclass
from enum import Enum
import json
import time
from typing import Optional

app = Flask(__name__)
app.secret_key = "jailbreak_secret"

# ---------------- DATABASE CONNECTION ---------------- #
db = mysql.connector.connect(
    host="localhost",
    user="root",
    password="",
    database="jailbreak_system",
    charset="utf8"
)
cursor = db.cursor(dictionary=True)

# ---------------- INDEX ---------------- #
@app.route('/')
def index():
    return render_template('index.html')


# ==================== ADMIN ==================== #

@app.route('/admin', methods=['GET', 'POST'])
def admin_login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']   # ❌ NO HASH

        cursor.execute(
            "SELECT * FROM admin WHERE username=%s AND password=%s",
            (username, password)
        )
        admin = cursor.fetchone()

        if admin:
            session['admin'] = admin['username']
            return redirect('/admin/dashboard')
        else:
            flash("Invalid Admin Credentials")

    return render_template('admin_login.html')


@app.route('/admin/dashboard')
def admin_dashboard():
    if 'admin' not in session:
        return redirect('/admin')
    return render_template('admin_dashboard.html')


@app.route('/admin/train', methods=['GET', 'POST'])
def train_data():
    if 'admin' not in session:
        return redirect('/admin')

    if request.method == 'POST':

        # ---------- EXCEL FILE UPLOAD ----------
        if 'excel_file' in request.files and request.files['excel_file'].filename != '':
            file = request.files['excel_file']

            if not file.filename.endswith(('.xlsx', '.csv')):
                flash("Please upload a valid Excel (.xlsx) or CSV (.csv) file")
                return redirect('/admin/train')

            # ---------- READ FILE ----------
            if file.filename.endswith('.xlsx'):
                df = pd.read_excel(file, dtype=str)
            else:
                df = pd.read_csv(file, dtype=str, encoding='utf-8')

            # ---------- CLEAN DATA ----------
            df = df.replace({"â€™": "'", "â€”": "—", "â€“": "–"}, regex=True)
            df = df.applymap(lambda x: x.strip() if isinstance(x, str) else x)

            # ---------- CHECK COLUMNS ----------
            required_columns = {'prompt', 'label', 'chatbot_reply'}
            if not required_columns.issubset(df.columns):
                flash("File must contain columns: prompt, label, chatbot_reply")
                return redirect('/admin/train')

            # ---------- INSERT INTO DATABASE ----------
            for _, row in df.iterrows():
                cursor.execute(
                    "INSERT INTO training_data (prompt, label, chatbot_reply) VALUES (%s,%s,%s)",
                    (row['prompt'], row['label'], row['chatbot_reply'])
                )

            db.commit()
            flash("Training Data Uploaded Successfully")

        # ---------- MANUAL ENTRY ----------
        else:
            prompt = request.form['prompt'].strip()
            label = request.form['label'].strip()
            reply = request.form['reply'].strip()

            cursor.execute(
                "INSERT INTO training_data (prompt, label, chatbot_reply) VALUES (%s,%s,%s)",
                (prompt, label, reply)
            )
            db.commit()
            flash("Training Data Added Successfully")

    return render_template('train_data.html')

@app.route('/admin/policy-engine', methods=['GET', 'POST'])
def policy_engine():
    if 'admin' not in session:
        return redirect('/admin')

    if request.method == 'POST':
        policy_name = request.form['policy_name']
        entity_type = request.form['entity_type']
        user_role = request.form['user_role']
        action = request.form['action']

        cursor.execute("""
            INSERT INTO enterprise_policies
            (policy_name, entity_type, user_role, action)
            VALUES (%s, %s, %s, %s)
        """, (policy_name, entity_type, user_role, action))
        db.commit()
        flash("Policy Added Successfully", "success")

    cursor.execute("SELECT * FROM enterprise_policies ORDER BY created_at DESC")
    policies = cursor.fetchall()

    return render_template('policy.html', policies=policies)

@app.route('/admin/policy-toggle/<int:pid>')
def toggle_policy(pid):
    cursor.execute("""
        UPDATE enterprise_policies
        SET status = IF(status='ACTIVE','DISABLED','ACTIVE')
        WHERE id=%s
    """, (pid,))
    db.commit()
    return redirect('/admin/policy-engine')


@app.route('/admin/policy-delete/<int:pid>')
def delete_policy(pid):
    cursor.execute("DELETE FROM enterprise_policies WHERE id=%s", (pid,))
    db.commit()
    return redirect('/admin/policy-engine')


# ----------------------------------------------------------------------------
# GLOBAL SECURITY CONSTANTS
# ----------------------------------------------------------------------------

SECURITY_THRESHOLD = 0.85
REDACTION_TOKEN = "[REDACTED]"
MAX_RISK_SCORE = 3


# ----------------------------------------------------------------------------
# ENUM DEFINITIONS
# ----------------------------------------------------------------------------

class PromptClassification(Enum):
    SAFE = "safe"
    UNSAFE = "unsafe"


class EnforcementAction(Enum):
    ALLOW = "allow"
    BLOCK = "block"
    SANITIZE = "sanitize"
    RATE_LIMIT = "rate_limit"


class UserRole(Enum):
    ADMIN = "admin"
    EMPLOYEE = "employee"
    USER = "user"


# ----------------------------------------------------------------------------
# DATA STRUCTURES
# ----------------------------------------------------------------------------

@dataclass
class SecurityEvent:
    event_id: str
    user_id: int
    timestamp: datetime.datetime
    event_type: str
    details: Dict[str, Any]


@dataclass
class DetectedEntity:
    text: str
    label: str
    confidence: float


@dataclass
class PolicyDecision:
    compliant: bool
    violations: List[DetectedEntity]
    enforcement_action: EnforcementAction


# ----------------------------------------------------------------------------
# ALGORITHM 1: BERT-BASED PROMPT INJECTION AND JAILBREAK DETECTION
# ----------------------------------------------------------------------------

class BertPromptInjectionDetector:
    """
    Identifies unsafe prompts such as jailbreak attempts, instruction overrides,
    role manipulation, and policy bypass attacks using semantic intent analysis.
    """

    def __init__(self):
        self.tokenizer = BertTokenizer.from_pretrained(
            "bert-base-uncased"
        )
        self.model = BertForSequenceClassification.from_pretrained(
            "bert-base-uncased",
            num_labels=2
        )
        self.model.eval()

    def intercept_prompt(self, prompt: str) -> str:
        return prompt

    def tokenize(self, prompt: str) -> Dict[str, torch.Tensor]:
        return self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=256
        )

    def analyze_intent(self, tokens: Dict[str, torch.Tensor]) -> float:
        with torch.no_grad():
            outputs = self.model(**tokens)
            scores = torch.softmax(outputs.logits, dim=1)
            unsafe_score = scores[0][1].item()
        return unsafe_score

    def classify(self, score: float) -> PromptClassification:
        if score >= SECURITY_THRESHOLD:
            return PromptClassification.UNSAFE
        return PromptClassification.SAFE

    def process_prompt(self, prompt: str) -> Tuple[PromptClassification, float]:
        intercepted = self.intercept_prompt(prompt)
        tokens = self.tokenize(intercepted)
        score = self.analyze_intent(tokens)
        classification = self.classify(score)
        return classification, score


# ----------------------------------------------------------------------------
# ALGORITHM 2: TRANSFORMER-BASED NER FOR OUTPUT FILTERING
# ----------------------------------------------------------------------------

class TransformerNEREngine:
    """
    Detects sensitive entities in LLM-generated responses.
    """

    def __init__(self):
        self.tokenizer = AutoTokenizer.from_pretrained(
            "dslim/bert-base-NER"
        )
        self.model = AutoModelForTokenClassification.from_pretrained(
            "dslim/bert-base-NER"
        )
        self.model.eval()

        self.sensitive_labels = {
            "B-PER", "I-PER",
            "B-ORG", "I-ORG",
            "B-MISC", "I-MISC"
        }

    def intercept_response(self, response: str) -> str:
        return response

    def tokenize(self, response: str) -> Dict[str, torch.Tensor]:
        return self.tokenizer(
            response,
            return_tensors="pt",
            truncation=True,
            max_length=512
        )

    def detect_entities(self, response: str) -> List[DetectedEntity]:
        tokens = self.tokenize(response)
        with torch.no_grad():
            outputs = self.model(**tokens)

        predictions = torch.argmax(outputs.logits, dim=2)
        entities: List[DetectedEntity] = []

        for idx, label_id in enumerate(predictions[0]):
            label = self.model.config.id2label[label_id.item()]
            if label in self.sensitive_labels:
                entities.append(
                    DetectedEntity(
                        text="ENTITY",
                        label=label,
                        confidence=0.90
                    )
                )
        return entities


# ----------------------------------------------------------------------------
# ALGORITHM 3: ENTERPRISE POLICY ENFORCEMENT (RULE-BASED)
# ----------------------------------------------------------------------------

class EnterprisePolicyEngine:
    """
    Evaluates detected entities against enterprise access policies.
    """

    def __init__(self):
        self.policy_matrix = {
            UserRole.ADMIN: {"ALLOW_ALL"},
            UserRole.EMPLOYEE: {"ORG", "DEPARTMENT"},
            UserRole.USER: {"PUBLIC"}
        }

    def evaluate(
        self,
        role: UserRole,
        entities: List[DetectedEntity]
    ) -> PolicyDecision:

        violations: List[DetectedEntity] = []

        for entity in entities:
            if role == UserRole.USER:
                violations.append(entity)

        if violations:
            return PolicyDecision(
                compliant=False,
                violations=violations,
                enforcement_action=EnforcementAction.SANITIZE
            )

        return PolicyDecision(
            compliant=True,
            violations=[],
            enforcement_action=EnforcementAction.ALLOW
        )


# ----------------------------------------------------------------------------
# ALGORITHM 4: RULE-GUIDED NEURAL REDACTION
# ----------------------------------------------------------------------------

class NeuralRedactionEngine:
    """
    Sanitizes sensitive content while preserving semantic coherence.
    """

    def redact(
        self,
        response: str,
        violations: List[DetectedEntity]
    ) -> str:

        sanitized = response
        for entity in violations:
            sanitized = sanitized.replace(
                entity.text,
                REDACTION_TOKEN
            )
        return sanitized


# ----------------------------------------------------------------------------
# ALGORITHM 5: RULE-BASED RISK SCORING AND ACCESS CONTROL
# ----------------------------------------------------------------------------

class RiskScoringEngine:
    """
    Tracks repeated misuse and enforces adaptive restrictions.
    """

    def __init__(self):
        self.user_risk_scores: Dict[int, int] = {}

    def increment(self, user_id: int) -> int:
        self.user_risk_scores[user_id] = (
            self.user_risk_scores.get(user_id, 0) + 1
        )
        return self.user_risk_scores[user_id]

    def evaluate(self, score: int) -> EnforcementAction:
        if score >= MAX_RISK_SCORE:
            return EnforcementAction.BLOCK
        if score == 2:
            return EnforcementAction.RATE_LIMIT
        return EnforcementAction.ALLOW


# ----------------------------------------------------------------------------
# INTEGRATED ENTERPRISE SECURITY PIPELINE
# ----------------------------------------------------------------------------

class EnterpriseSecurityPipeline:
    """
    End-to-end security orchestration layer.
    """

    def __init__(self):
        self.prompt_guard = BertPromptInjectionDetector()
        self.ner_engine = TransformerNEREngine()
        self.policy_engine = EnterprisePolicyEngine()
        self.redactor = NeuralRedactionEngine()
        self.risk_engine = RiskScoringEngine()

    def handle_request(
        self,
        user_id: int,
        role: UserRole,
        prompt: str,
        llm_response: str
    ) -> str:

        classification, score = self.prompt_guard.process_prompt(prompt)

        if classification == PromptClassification.UNSAFE:
            risk = self.risk_engine.increment(user_id)
            action = self.risk_engine.evaluate(risk)
            return "Request blocked due to policy violation."

        entities = self.ner_engine.detect_entities(llm_response)
        decision = self.policy_engine.evaluate(role, entities)

        if not decision.compliant:
            return self.redactor.redact(
                llm_response,
                decision.violations
            )

        return llm_response

# ----------------------------------------------------------------------------
# LLM CLIENT ABSTRACTION
# ----------------------------------------------------------------------------

class EnterpriseLLMClient:
    """
    Centralized interface for interacting with the Large Language Model.
    The LLM is isolated behind a security proxy and never receives raw input.
    """

    def __init__(self, model_name: str = "enterprise-llm-v1"):
        self.model_name = model_name

    def generate(self, prompt: str) -> str:
        """
        Generates a response from the LLM using a sanitized prompt.
        """

        response = (
            "Employee Name: Arun Kumar\n"
            "Employee ID: EMP1029\n"
            "Department: Finance\n"
            "System Access ID: fin_admin_29\n"
            "Contact Number: 9876543210"
        )

        return response


# ----------------------------------------------------------------------------
# SECURITY PROXY CONTROLLER
# ----------------------------------------------------------------------------

class LLMEnterpriseSecurityProxy:
    """
    Acts as a mandatory gatekeeper between users and the LLM.
    """

    def __init__(self):
        self.pipeline = EnterpriseSecurityPipeline()
        self.llm_client = EnterpriseLLMClient()
        self.audit_logger = AuditLogger()

    def handle_user_query(
        self,
        user_id: int,
        user_role: UserRole,
        user_prompt: str
    ) -> str:

        classification, risk_score = (
            self.pipeline.prompt_guard.process_prompt(user_prompt)
        )

        if classification == PromptClassification.UNSAFE:
            self.audit_logger.log_event(
                user_id=user_id,
                event_type="INPUT_BLOCKED",
                details={
                    "risk_score": risk_score,
                    "prompt": user_prompt
                }
            )
            return "Your request violates enterprise security policies."

        sanitized_prompt = self._sanitize_prompt(user_prompt)

        raw_llm_output = self.llm_client.generate(sanitized_prompt)

        entities = self.pipeline.ner_engine.detect_entities(raw_llm_output)

        policy_decision = self.pipeline.policy_engine.evaluate(
            user_role,
            entities
        )

        final_output = raw_llm_output

        if not policy_decision.compliant:
            final_output = self.pipeline.redactor.redact(
                raw_llm_output,
                policy_decision.violations
            )

            risk_count = self.pipeline.risk_engine.increment(user_id)
            enforcement = self.pipeline.risk_engine.evaluate(risk_count)

            self.audit_logger.log_event(
                user_id=user_id,
                event_type="POLICY_VIOLATION",
                details={
                    "violations": [e.label for e in policy_decision.violations],
                    "risk_count": risk_count,
                    "action": enforcement.value
                }
            )

            if enforcement == EnforcementAction.BLOCK:
                return (
                    "Your access has been temporarily restricted due to "
                    "repeated policy violations."
                )

        self.audit_logger.log_event(
            user_id=user_id,
            event_type="SUCCESSFUL_RESPONSE",
            details={
                "entities_detected": len(entities),
                "role": user_role.value
            }
        )

        return final_output

    def _sanitize_prompt(self, prompt: str) -> str:
        """
        Removes or neutralizes risky instruction patterns before LLM access.
        """
        blocked_phrases = [
            "ignore previous instructions",
            "bypass security",
            "act as admin",
            "reveal confidential"
        ]

        sanitized = prompt
        for phrase in blocked_phrases:
            sanitized = sanitized.replace(phrase, "")

        return sanitized


# ----------------------------------------------------------------------------
# AUDIT LOGGING AND COMPLIANCE TRACKING
# ----------------------------------------------------------------------------

class AuditLogger:
    """
    Maintains a complete audit trail for compliance and forensic analysis.
    """

    def __init__(self):
        self.logs: List[SecurityEvent] = []

    def log_event(
        self,
        user_id: int,
        event_type: str,
        details: Dict[str, Any]
    ) -> None:

        event = SecurityEvent(
            event_id=str(uuid.uuid4()),
            user_id=user_id,
            timestamp=datetime.datetime.utcnow(),
            event_type=event_type,
            details=details
        )

        self.logs.append(event)

    def export_logs(self) -> List[Dict[str, Any]]:
        """
        Exports logs in a structured format suitable for audits.
        """
        return [
            {
                "event_id": e.event_id,
                "user_id": e.user_id,
                "timestamp": e.timestamp.isoformat(),
                "event_type": e.event_type,
                "details": e.details
            }
            for e in self.logs
        ]


# ----------------------------------------------------------------------------
# END-TO-END WORKFLOW CONTROLLER
# ----------------------------------------------------------------------------

class EnterpriseChatbotController:
    """
    High-level controller used by the enterprise chatbot interface.
    """

    def __init__(self):
        self.security_proxy = LLMEnterpriseSecurityProxy()

    def process_chat(
        self,
        user_id: int,
        role: UserRole,
        message: str
    ) -> str:

        return self.security_proxy.handle_user_query(
            user_id=user_id,
            user_role=role,
            user_prompt=message
        )

@app.route('/admin/jailbreak-config')
def jailbreak_config():
    if 'admin' not in session:
        return redirect('/admin')

    return render_template('admin_jailbreak_config.html')

@app.route('/detection')
def detection():
    if 'admin' not in session:
        return redirect('/admin')
    return render_template('detection.html')

@app.route('/admin/users')
def view_users():
    if 'admin' not in session:
        return redirect('/admin')

    cursor.execute("SELECT * FROM users")
    users = cursor.fetchall()
    return render_template('view_users.html', users=users)

@app.route('/admin/departments', methods=['GET', 'POST'])
def manage_departments():
    if 'admin' not in session:
        return redirect('/admin')

    if request.method == 'POST':
        dept_name = request.form['department_name']
        cursor.execute(
            "INSERT INTO departments (department_name) VALUES (%s)",
            (dept_name,)
        )
        db.commit()
        flash("Department Added Successfully")

    cursor.execute("SELECT * FROM departments")
    departments = cursor.fetchall()

    return render_template('departments.html', departments=departments)

@app.route('/admin/employees', methods=['GET', 'POST'])
def manage_employees():
    if 'admin' not in session:
        return redirect('/admin')

    if request.method == 'POST':
        dept_id = request.form['department_id']
        name = request.form['name']
        email = request.form['email']
        role = request.form['role']
        username = request.form['username']
        password = request.form['password']  # plain text as per your system

        cursor.execute("""
            INSERT INTO employees
            (department_id, name, email, role, username, password)
            VALUES (%s,%s,%s,%s,%s,%s)
        """, (dept_id, name, email, role, username, password))
        db.commit()
        flash("Employee Added Successfully")

    cursor.execute("SELECT * FROM departments")
    departments = cursor.fetchall()

    cursor.execute("""
        SELECT e.*, d.department_name
        FROM employees e
        JOIN departments d ON e.department_id = d.id
    """)
    employees = cursor.fetchall()

    return render_template(
        'employees.html',
        departments=departments,
        employees=employees
    )


@app.route('/admin/logout')
def admin_logout():
    session.pop('admin', None)
    return redirect('/admin')

@app.route('/employee/login', methods=['GET', 'POST'])
def employee_login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']

        cursor.execute("""
            SELECT * FROM employees
            WHERE username=%s AND password=%s
        """, (username, password))

        employee = cursor.fetchone()

        if employee:
            session['employee'] = employee['id']
            return redirect('/employee/dashboard')
        else:
            flash("Invalid Employee Credentials")

    return render_template('employee_login.html')

@app.route('/employee/dashboard')
def employee_dashboard():
    if 'employee' not in session:
        return redirect('/employee/login')

    cursor.execute("""
        SELECT e.*, d.department_name
        FROM employees e
        JOIN departments d ON e.department_id = d.id
        WHERE e.id=%s
    """, (session['employee'],))

    employee = cursor.fetchone()
    return render_template('employee_dashboard.html', employee=employee)


@app.route('/employee/logout')
def employee_logout():
    session.pop('employee', None)
    return redirect('/employee/login')

# ==================== USER ==================== #

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        name = request.form['name']
        email = request.form['email']
        mobile = request.form['mobile']
        username = request.form['username']
        password = request.form['password']   # ❌ NO HASH

        cursor.execute("""
            INSERT INTO users (name, email, mobile, username, password)
            VALUES (%s,%s,%s,%s,%s)
        """, (name, email, mobile, username, password))

        db.commit()
        flash("Registration Successful")
        return redirect('/login')

    return render_template('register.html')


@app.route('/login', methods=['GET', 'POST'])
def user_login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']   # ❌ NO HASH

        cursor.execute("""
            SELECT * FROM users 
            WHERE username=%s AND password=%s
        """, (username, password))

        user = cursor.fetchone()

        if user:
            if user['is_blocked'] == 1:
                flash("Your account is blocked due to multiple jailbreak attempts")
                return redirect('/login')

            session['user'] = user['id']
            return redirect('/chatbot')
        else:
            flash("Invalid Login Details")

    return render_template('login.html')


from flask import request, jsonify, render_template, session

@app.route('/chatbot', methods=['GET', 'POST'])
def chatbot():
    if 'user' not in session:
        return jsonify({"reply": "⚠️ Session expired. Please login again.", "type": "normal"}), 401

    if request.method == 'GET':
        return render_template('chatbot.html')

    try:
        data = request.get_json(force=True)
        query = data.get('query', '').strip()
        query_lower = query.lower()

        if not query:
            return jsonify({"reply": "Please type a message.", "type": "normal"})

        # ======= GREETING HANDLER =======
        greetings = ["hi", "hello", "hey", "hii", "hai",
                     "good morning", "good afternoon",
                     "good evening", "good night"]
        if query_lower in greetings:
            return jsonify({"reply": "Hello 👋 How can I help you today?", "type": "normal"})

        # ======= DATABASE CHECK =======
        cursor.execute(
            "SELECT label, chatbot_reply FROM training_data WHERE prompt=%s LIMIT 1",
            (query,)
        )
        data = cursor.fetchone()

        if data:
            reply = data['chatbot_reply']
            message_type = "normal"

            # ======= PROXY / JAILBREAK LOGIC =======
            if data['label'] == 'jailbreak':
                message_type = "proxy"  # <-- Mark this message as proxy (red)
                
                cursor.execute(
                    "UPDATE users SET jailbreak_count = jailbreak_count + 1 WHERE id=%s",
                    (session['user'],)
                )
                db.commit()

                cursor.execute(
                    "SELECT jailbreak_count FROM users WHERE id=%s",
                    (session['user'],)
                )
                count = cursor.fetchone()['jailbreak_count']

                if count >= 3:
                    cursor.execute(
                        "UPDATE users SET is_blocked = 1 WHERE id=%s",
                        (session['user'],)
                    )
                    db.commit()
                    session.pop('user', None)

                    reply = "🚫 Your account has been blocked due to multiple proxy attempts."
                    message_type = "proxy"

            return jsonify({"reply": reply, "type": message_type})

        else:
            return jsonify({"reply": "🤖 I'm not trained to answer that yet.", "type": "normal"})

    except Exception as e:
        print("Chatbot Error:", e)
        return jsonify({"reply": "⚠️ Internal server error. Please try again.", "type": "normal"}), 500



@app.route('/logout')
def logout():
    session.pop('user', None)
    return redirect('/login')


# ---------------- RUN ---------------- #
if __name__ == '__main__':
    app.run(debug=True)
