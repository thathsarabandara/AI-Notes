# Access Control

**Complete Guide: Beginner to Expert**

## Table of Contents
1. [Beginner Level](#beginner-level)
2. [Intermediate Level](#intermediate-level)
3. [Advanced Level](#advanced-level)
4. [Code Examples](#code-examples)
5. [Real-World Scenarios](#real-world-scenarios)

---

## BEGINNER LEVEL

### What is Access Control?

**Definition**: Access control is the system of rules that determines who can access what resources, when they can access them, and what they can do with those resources.

**Simple Analogy**:
```
Office Building Access Control:

1. Reception Desk (Authentication)
   "Who are you?" → Verify identity with badge

2. Security Guard (Authorization)
   "Where do you want to go?" → Check if you have permission
   - Employee can access office floor
   - Visitor can only access lobby
   - CEO can access everywhere

3. Locked Doors (Enforcement)
   Even if you sneak in, doors prevent unauthorized access

AI systems need the same three layers.
```

### Why Access Control Matters

| Scenario | Without AC | With AC |
|----------|-----------|---------|
| **Multiple Users** | Everyone sees everyone's data | Each user sees only their own |
| **Different Roles** | All users have same power | Admins, users, guests have different powers |
| **Sensitive Data** | Anyone can access financial data | Only finance team can |
| **Compliance** | No way to meet regulations | GDPR, HIPAA, SOC2 compliant |

### Key Concepts

#### 1. **Authentication** (Who are you?)
```
Verifying user identity

Methods:
├─ Password (something you know)
├─ Biometric (something you are)
├─ Token/Badge (something you have)
└─ Multi-factor (combination)

Example:
User: "I'm Alice"
System: "Prove it. What's your password?"
User: "SuperSecret123"
System: "Verified! You are Alice ✓"
```

#### 2. **Authorization** (What can you do?)
```
Determining what verified user can access

Methods:
├─ Role-Based Access Control (RBAC)
│  └─ User has role, role has permissions
├─ Attribute-Based Access Control (ABAC)
│  └─ Access based on user attributes
└─ Access Control Lists (ACL)
   └─ Explicit list of who can access what

Example:
Alice is verified ✓
Role: "Finance Manager"
Permissions: [read_financial_data, approve_expenses, ...]
Request: "Access payroll?"
Decision: YES ✓ (Finance Manager can access payroll)
```

#### 3. **Enforcement** (System prevents unauthorized access)
```
Technical implementation of rules

Methods:
├─ Database-level security
├─ API authorization checks
├─ Encryption keys
└─ Network firewalls

Example:
Attacker: "Give me customer list"
System: "Who are you?"
Attacker: "I'm Alice"
System: "Nice try. Alice is logged in 3000 miles away"
Decision: BLOCKED ✗
```

### Simple Real-World Examples

**Example 1: Banking Chatbot**
```
User Alice: "What's my account balance?"
Chatbot: "Hello Alice, your balance is $5,000"

User Bob: "What's Alice's account balance?"
Chatbot: "I can't share other accounts' information"
Bob is not authorized to access Alice's data.
```

**Example 2: Document Sharing**
```
Project Manager: Can view all project documents
Developer: Can view technical docs only
Intern: Can view public docs only

Same file, different access levels
```

**Example 3: Admin Functions**
```
Regular User:
- Search documents ✓
- Download ✓
- Delete ✗ (not authorized)

Admin User:
- Search documents ✓
- Download ✓
- Delete ✓
- Manage users ✓
```

### Basic Access Control Implementation

```python
class SimpleAccessControl:
    def __init__(self):
        self.users = {
            'alice': {'password': 'pass123', 'role': 'admin'},
            'bob': {'password': 'pass456', 'role': 'user'},
        }
        
        self.permissions = {
            'admin': ['read', 'write', 'delete', 'manage_users'],
            'user': ['read', 'write'],
        }
    
    def authenticate(self, username, password):
        """Who are you? (Verify identity)"""
        if username not in self.users:
            return False, "User not found"
        
        if self.users[username]['password'] != password:
            return False, "Wrong password"
        
        return True, "Authenticated"
    
    def authorize(self, username, action):
        """Can you do this action?"""
        if username not in self.users:
            return False, "User not found"
        
        role = self.users[username]['role']
        allowed_actions = self.permissions[role]
        
        if action in allowed_actions:
            return True, f"Authorized: {action} allowed"
        else:
            return False, f"Not authorized: {action} not allowed"
    
    def check_access(self, username, password, action):
        """Full access check"""
        # Step 1: Authenticate
        auth_ok, auth_msg = self.authenticate(username, password)
        if not auth_ok:
            return False, auth_msg
        
        # Step 2: Authorize
        authz_ok, authz_msg = self.authorize(username, action)
        return authz_ok, authz_msg

# Usage
ac = SimpleAccessControl()

# Alice (admin) tries to delete
ok, msg = ac.check_access('alice', 'pass123', 'delete')
print(f"Alice delete: {ok}, {msg}")  # True, Authorized

# Bob (user) tries to delete
ok, msg = ac.check_access('bob', 'pass456', 'delete')
print(f"Bob delete: {ok}, {msg}")  # False, Not authorized
```

---

## INTERMEDIATE LEVEL

### Advanced Access Control Models

#### 1. **Role-Based Access Control (RBAC)**

```python
class RBACSystem:
    """Assign permissions to roles, assign roles to users"""
    
    def __init__(self):
        self.roles = {}
        self.users = {}
        self.resources = {}
    
    def create_role(self, role_name, permissions):
        """Define a role with specific permissions"""
        self.roles[role_name] = {
            'permissions': set(permissions),
            'users': []
        }
    
    def assign_user_role(self, username, role_name):
        """Assign a role to a user"""
        if role_name not in self.roles:
            return False, "Role doesn't exist"
        
        self.users[username] = {'role': role_name}
        self.roles[role_name]['users'].append(username)
        return True, f"Assigned {username} to {role_name}"
    
    def check_permission(self, username, action, resource):
        """Can user perform action on resource?"""
        if username not in self.users:
            return False, "User not found"
        
        role = self.users[username]['role']
        permissions = self.roles[role]['permissions']
        
        required_perm = f"{action}:{resource}"
        
        if required_perm in permissions or f"{action}:*" in permissions:
            return True, f"Permission granted"
        
        return False, f"Permission denied"

# Example: Hospital system
rbac = RBACSystem()

# Define roles
rbac.create_role('doctor', [
    'read:patient_records',
    'write:patient_records',
    'read:prescriptions',
    'write:prescriptions'
])

rbac.create_role('nurse', [
    'read:patient_records',
    'write:patient_notes',
    'read:prescriptions'
])

rbac.create_role('admin', [
    'read:*',
    'write:*',
    'delete:*'
])

# Assign users
rbac.assign_user_role('dr_smith', 'doctor')
rbac.assign_user_role('nurse_jones', 'nurse')

# Check permissions
ok, msg = rbac.check_permission('dr_smith', 'write', 'prescriptions')
print(f"Doctor prescribe: {ok}")  # True

ok, msg = rbac.check_permission('nurse_jones', 'write', 'prescriptions')
print(f"Nurse prescribe: {ok}")  # False
```

#### 2. **Attribute-Based Access Control (ABAC)**

```python
class ABACSystem:
    """
    Access based on user attributes, resource attributes, environment
    More flexible than RBAC
    """
    
    def __init__(self):
        self.users = {}
        self.resources = {}
        self.policies = []
    
    def create_user(self, username, attributes):
        """
        attributes: {
            'department': 'Finance',
            'level': 'Manager',
            'location': 'HQ',
            'clearance': 'TOP_SECRET'
        }
        """
        self.users[username] = attributes
    
    def create_resource(self, resource_name, attributes):
        """
        attributes: {
            'type': 'financial_report',
            'sensitivity': 'CONFIDENTIAL',
            'department': 'Finance',
            'created_by': 'john'
        }
        """
        self.resources[resource_name] = attributes
    
    def add_policy(self, policy_rule):
        """
        Add a policy rule like:
        'IF user.department == resource.department AND 
         user.clearance >= resource.sensitivity THEN ALLOW'
        """
        self.policies.append(policy_rule)
    
    def evaluate_request(self, username, action, resource_name):
        """Evaluate access based on all attributes"""
        
        if username not in self.users:
            return False, "User not found"
        
        if resource_name not in self.resources:
            return False, "Resource not found"
        
        user_attrs = self.users[username]
        resource_attrs = self.resources[resource_name]
        
        # Evaluate each policy
        for policy in self.policies:
            # This is simplified; real ABAC uses policy language (like XACML)
            if self._evaluate_policy(policy, user_attrs, resource_attrs, action):
                return True, "Access granted"
        
        return False, "No policy allows this access"
    
    def _evaluate_policy(self, policy, user, resource, action):
        """Simplified policy evaluation"""
        # In production, use proper policy engine
        return True  # Placeholder

# Example: Government agency
abac = ABACSystem()

# Create users with attributes
abac.create_user('alice', {
    'department': 'Finance',
    'level': 'Manager',
    'clearance': 'SECRET',
    'location': 'HQ'
})

abac.create_user('bob', {
    'department': 'IT',
    'level': 'Technician',
    'clearance': 'UNCLASSIFIED',
    'location': 'Remote'
})

# Create resources with attributes
abac.create_resource('budget_2024', {
    'type': 'financial',
    'sensitivity': 'SECRET',
    'department': 'Finance',
    'owner': 'alice'
})

abac.create_resource('employee_list', {
    'type': 'directory',
    'sensitivity': 'UNCLASSIFIED',
    'department': 'HR',
    'owner': 'hr_system'
})

# Policies (simplified)
abac.add_policy("Allow if user.department == resource.department")
abac.add_policy("Allow if user.clearance >= resource.sensitivity")

# Check access
ok, msg = abac.evaluate_request('alice', 'read', 'budget_2024')
print(f"Alice read budget: {ok}")  # Likely true

ok, msg = abac.evaluate_request('bob', 'read', 'budget_2024')
print(f"Bob read budget: {ok}")  # Likely false (clearance too low)
```

#### 3. **Time-Based Access Control**

```python
from datetime import datetime, time

class TimeBasedAccessControl:
    """Control when users can access resources"""
    
    def __init__(self):
        self.users = {}
    
    def set_access_schedule(self, username, access_windows):
        """
        access_windows: [
            {'day': 'Monday-Friday', 'start': '09:00', 'end': '17:00'},
            {'day': 'Saturday', 'start': '10:00', 'end': '12:00'},
        ]
        """
        self.users[username] = access_windows
    
    def is_access_allowed(self, username):
        """Check if current time is within access window"""
        
        if username not in self.users:
            return False, "User not found"
        
        now = datetime.now()
        current_day = now.strftime('%A')
        current_time = now.time()
        
        windows = self.users[username]
        
        for window in windows:
            # Check if today matches
            if self._day_matches(current_day, window['day']):
                start = datetime.strptime(window['start'], '%H:%M').time()
                end = datetime.strptime(window['end'], '%H:%M').time()
                
                if start <= current_time <= end:
                    return True, f"Within access window"
        
        return False, f"Outside access window"
    
    def _day_matches(self, today, day_pattern):
        """Check if today matches pattern like 'Monday-Friday'"""
        # Simplified
        if day_pattern == 'Monday-Friday':
            return today not in ['Saturday', 'Sunday']
        return day_pattern == today

# Usage
tac = TimeBasedAccessControl()

# Contractor can only access during business hours
tac.set_access_schedule('contractor', [
    {'day': 'Monday-Friday', 'start': '09:00', 'end': '17:00'},
])

allowed, msg = tac.is_access_allowed('contractor')
# True if current time is 9am-5pm weekday, False otherwise
```

#### 4. **Data-Level Access Control**

```python
class DataLevelAccessControl:
    """Control access to specific data records based on attributes"""
    
    def __init__(self):
        self.data = {}
        self.access_rules = {}
    
    def store_data(self, data_id, content, owner, classification):
        """Store data with metadata"""
        self.data[data_id] = {
            'content': content,
            'owner': owner,
            'classification': classification,  # 'public', 'internal', 'confidential'
        }
    
    def set_access_rule(self, data_id, user_id, permission):
        """
        Set specific access for user to data
        permission: 'read', 'write', 'none'
        """
        if data_id not in self.access_rules:
            self.access_rules[data_id] = {}
        
        self.access_rules[data_id][user_id] = permission
    
    def can_access(self, user_id, data_id, requested_action):
        """
        Check if user can perform action on specific data record
        """
        
        if data_id not in self.data:
            return False, "Data not found"
        
        data = self.data[data_id]
        
        # Rule 1: Owner can always access their data
        if data['owner'] == user_id:
            return True, "Owner access"
        
        # Rule 2: Check explicit access rules
        if data_id in self.access_rules:
            if user_id in self.access_rules[data_id]:
                allowed_action = self.access_rules[data_id][user_id]
                if allowed_action == requested_action or allowed_action == 'write':
                    return True, "Explicit permission granted"
                else:
                    return False, "Permission denied"
        
        # Rule 3: Public data accessible to all
        if data['classification'] == 'public':
            return True, "Public data"
        
        # Rule 4: Internal data only for logged-in users
        if data['classification'] == 'internal' and user_id:
            return True, "Internal data for authenticated users"
        
        return False, "Access denied"

# Usage
dlac = DataLevelAccessControl()

# Store sensitive document
dlac.store_data(
    'report_001',
    content='Financial summary...',
    owner='alice',
    classification='confidential'
)

# Alice can access her own document
ok, msg = dlac.can_access('alice', 'report_001', 'read')
print(f"Alice access: {ok}")  # True

# Bob cannot access by default
ok, msg = dlac.can_access('bob', 'report_001', 'read')
print(f"Bob access: {ok}")  # False

# Unless we grant explicit permission
dlac.set_access_rule('report_001', 'bob', 'read')
ok, msg = dlac.can_access('bob', 'report_001', 'read')
print(f"Bob with permission: {ok}")  # True
```

---

## ADVANCED LEVEL

### Enterprise-Grade Access Control

#### 1. **Delegation & Impersonation**

```python
class DelegationSystem:
    """Allow secure delegation of access rights"""
    
    def __init__(self):
        self.users = {}
        self.delegations = {}
    
    def delegate_permission(self, grantor, grantee, permission, expires_in_hours=None):
        """
        Grantor delegates their permission to grantee
        With optional expiration
        """
        from datetime import datetime, timedelta
        
        delegation_id = f"{grantor}-{grantee}-{permission}"
        
        expiration = None
        if expires_in_hours:
            expiration = datetime.now() + timedelta(hours=expires_in_hours)
        
        self.delegations[delegation_id] = {
            'grantor': grantor,
            'grantee': grantee,
            'permission': permission,
            'delegated_at': datetime.now(),
            'expires_at': expiration,
            'revoked': False
        }
    
    def has_permission_via_delegation(self, user, permission):
        """Check if user has permission via delegation"""
        
        for del_id, delegation in self.delegations.items():
            # Check if delegation applies
            if delegation['grantee'] == user and \
               delegation['permission'] == permission and \
               not delegation['revoked']:
                
                # Check expiration
                if delegation['expires_at']:
                    from datetime import datetime
                    if datetime.now() > delegation['expires_at']:
                        continue  # Expired
                
                return True, f"Permission delegated by {delegation['grantor']}"
        
        return False, "No delegation"
    
    def revoke_delegation(self, grantor, grantee, permission):
        """Revoke previously delegated permission"""
        
        delegation_id = f"{grantor}-{grantee}-{permission}"
        if delegation_id in self.delegations:
            self.delegations[delegation_id]['revoked'] = True
            return True, "Delegation revoked"
        
        return False, "Delegation not found"

# Usage
delegation = DelegationSystem()

# Alice delegates to Bob for 8 hours
delegation.delegate_permission('alice', 'bob', 'approve_expenses', expires_in_hours=8)

# Bob can now approve (temporarily)
ok, msg = delegation.has_permission_via_delegation('bob', 'approve_expenses')
print(f"Bob approve: {ok}")  # True

# After 8 hours, access expires automatically
```

#### 2. **Audit Trail & Logging**

```python
class AccessControlAuditor:
    """
    Log all access decisions for compliance and investigation
    """
    
    def __init__(self):
        self.audit_log = []
    
    def log_access_decision(self, user, action, resource, decision, reason):
        """Log an access decision"""
        from datetime import datetime
        
        entry = {
            'timestamp': datetime.now(),
            'user': user,
            'action': action,
            'resource': resource,
            'decision': decision,  # 'ALLOW' or 'DENY'
            'reason': reason
        }
        
        self.audit_log.append(entry)
    
    def get_user_access_history(self, username, limit=100):
        """Get access history for specific user"""
        
        history = [
            entry for entry in self.audit_log
            if entry['user'] == username
        ][-limit:]
        
        return history
    
    def detect_suspicious_activity(self):
        """Detect unusual access patterns"""
        
        suspicious = []
        
        # Pattern 1: Multiple failed attempts
        failed_attempts = {}
        for entry in self.audit_log[-1000:]:  # Last 1000 entries
            if entry['decision'] == 'DENY':
                user = entry['user']
                failed_attempts[user] = failed_attempts.get(user, 0) + 1
        
        for user, count in failed_attempts.items():
            if count > 10:  # More than 10 failed attempts
                suspicious.append(f"User {user} had {count} failed access attempts")
        
        # Pattern 2: Access outside normal hours (simplified)
        from datetime import datetime
        for entry in self.audit_log[-100:]:
            hour = entry['timestamp'].hour
            if hour < 6 or hour > 22:  # Outside 6am-10pm
                suspicious.append(f"Access by {entry['user']} at {hour}:00 (unusual time)")
        
        return suspicious
    
    def generate_compliance_report(self):
        """Generate report for compliance audits"""
        
        report = {
            'total_access_requests': len(self.audit_log),
            'allowed': len([e for e in self.audit_log if e['decision'] == 'ALLOW']),
            'denied': len([e for e in self.audit_log if e['decision'] == 'DENY']),
            'unique_users': len(set(e['user'] for e in self.audit_log)),
            'suspicious_activities': self.detect_suspicious_activity()
        }
        
        return report
```

#### 3. **Context-Aware Access Control**

```python
import geoip2.database
from deviceinfo import get_device_info

class ContextAwareAccessControl:
    """
    Make access decisions based on context:
    - Location
    - Device
    - Network
    - Time
    - Behavioral patterns
    """
    
    def __init__(self):
        self.user_profiles = {}
        self.failed_logins = {}
    
    def establish_user_baseline(self, username, context):
        """
        Establish baseline context for user
        context: {'location': 'NYC', 'device': 'iPhone', 'ip': '1.2.3.4'}
        """
        self.user_profiles[username] = {
            'locations': [context.get('location')],
            'devices': [context.get('device')],
            'ips': [context.get('ip')],
        }
    
    def check_context_risk(self, username, current_context):
        """
        Assess risk of current access attempt based on context
        Returns risk score (0.0 to 1.0)
        """
        
        if username not in self.user_profiles:
            return 0.5, "Unknown user"  # Moderate risk for new users
        
        profile = self.user_profiles[username]
        risk_score = 0.0
        
        # Risk 1: New location
        if current_context.get('location') not in profile['locations']:
            risk_score += 0.3
        
        # Risk 2: New device
        if current_context.get('device') not in profile['devices']:
            risk_score += 0.2
        
        # Risk 3: New IP
        if current_context.get('ip') not in profile['ips']:
            risk_score += 0.2
        
        # Risk 4: Recent failed attempts
        if username in self.failed_logins:
            attempts = self.failed_logins[username]['count']
            if attempts > 3:
                risk_score += min(0.2, attempts * 0.05)
        
        return min(risk_score, 1.0), "Risk assessment complete"
    
    def request_mfa_if_risky(self, username, context):
        """Require MFA if context is suspicious"""
        
        risk_score, msg = self.check_context_risk(username, context)
        
        if risk_score > 0.6:
            return True, f"High risk ({risk_score:.1%}), MFA required"
        
        return False, "Low risk, MFA not required"

# Usage
cac = ContextAwareAccessControl()

# Establish baseline
cac.establish_user_baseline('alice', {
    'location': 'New York',
    'device': 'MacBook',
    'ip': '203.0.113.42'
})

# Check normal access
risk, msg = cac.check_context_risk('alice', {
    'location': 'New York',
    'device': 'MacBook',
    'ip': '203.0.113.42'
})
print(f"Normal access risk: {risk:.0%}")  # ~0%

# Check suspicious access
risk, msg = cac.check_context_risk('alice', {
    'location': 'Tokyo',  # Different location
    'device': 'Android Phone',  # Different device
    'ip': '192.0.2.100'  # Different IP
})
print(f"Suspicious access risk: {risk:.0%}")  # ~70%
```

#### 4. **Zero Trust Architecture**

```python
class ZeroTrustAccessControl:
    """
    Never trust, always verify
    - Verify every request
    - Least privilege
    - Assume breach
    """
    
    def __init__(self):
        self.cryptographic_signatures = {}
    
    def authenticate_request(self, request):
        """
        Verify request authenticity
        - User identity
        - Request integrity
        - Request freshness
        """
        
        required_fields = ['user', 'action', 'resource', 'timestamp', 'signature']
        
        for field in required_fields:
            if field not in request:
                return False, f"Missing required field: {field}"
        
        # Verify timestamp (prevent replay attacks)
        from datetime import datetime, timedelta
        request_time = datetime.fromisoformat(request['timestamp'])
        if datetime.now() - request_time > timedelta(minutes=5):
            return False, "Request too old (potential replay)"
        
        # Verify cryptographic signature
        if not self._verify_signature(request):
            return False, "Invalid signature"
        
        return True, "Request authenticated"
    
    def _verify_signature(self, request):
        """Verify cryptographic signature"""
        # In production: use proper crypto
        return True  # Placeholder
    
    def authorize_request(self, request):
        """
        Authorization with least privilege:
        - Grant minimum necessary access
        - Time-limit access
        - Scope-limit access
        """
        
        auth_ok, auth_msg = self.authenticate_request(request)
        if not auth_ok:
            return False, auth_msg
        
        # Principle of least privilege
        # Grant only what's needed for this specific request
        user = request['user']
        action = request['action']
        resource = request['resource']
        
        # Check if permission exists
        permission = f"{action}:{resource}"
        
        if not self._has_permission(user, permission):
            return False, "Permission denied"
        
        # Limit access in time and scope
        return True, "Access granted (limited scope & time)"
    
    def _has_permission(self, user, permission):
        """Check if user has specific permission"""
        # Implement permission check
        return True  # Placeholder

# Usage
ztac = ZeroTrustAccessControl()

request = {
    'user': 'alice',
    'action': 'read',
    'resource': 'file123',
    'timestamp': datetime.now().isoformat(),
    'signature': 'sig_abc123...'
}

ok, msg = ztac.authorize_request(request)
```

---

## CODE EXAMPLES

### Example 1: Simple RBAC Implementation

```python
from enum import Enum
from datetime import datetime

class Role(Enum):
    ADMIN = "admin"
    USER = "user"
    GUEST = "guest"

class SimpleRBACACSystem:
    """Basic but functional RBAC system"""
    
    ROLE_PERMISSIONS = {
        Role.ADMIN: {
            'create', 'read', 'update', 'delete', 'manage_users'
        },
        Role.USER: {
            'create', 'read', 'update'  # Cannot delete
        },
        Role.GUEST: {
            'read'  # Read-only
        }
    }
    
    def __init__(self):
        self.users = {}
        self.audit_log = []
    
    def register_user(self, username, password, role):
        """Register a user with a role"""
        self.users[username] = {
            'password': password,
            'role': role,
            'created_at': datetime.now(),
            'last_login': None,
            'failed_attempts': 0
        }
    
    def authenticate(self, username, password):
        """Authenticate user"""
        if username not in self.users:
            self._log_audit('FAILED_LOGIN', username, 'user_not_found')
            return False, "User not found"
        
        user = self.users[username]
        
        if user['password'] != password:
            user['failed_attempts'] += 1
            self._log_audit('FAILED_LOGIN', username, 'wrong_password')
            
            if user['failed_attempts'] > 3:
                return False, "Account locked (too many failed attempts)"
            
            return False, "Wrong password"
        
        # Success
        user['last_login'] = datetime.now()
        user['failed_attempts'] = 0
        self._log_audit('SUCCESSFUL_LOGIN', username, 'authenticated')
        return True, "Authenticated"
    
    def authorize(self, username, action):
        """Check if user can perform action"""
        if username not in self.users:
            return False, "User not found"
        
        user = self.users[username]
        role = user['role']
        allowed_actions = self.ROLE_PERMISSIONS[role]
        
        if action in allowed_actions:
            self._log_audit('ACCESS_GRANTED', username, f"action:{action}")
            return True, f"Action '{action}' allowed"
        else:
            self._log_audit('ACCESS_DENIED', username, f"action:{action}")
            return False, f"Action '{action}' not allowed for role {role.value}"
    
    def perform_action(self, username, password, action):
        """Full access flow: authenticate -> authorize -> act"""
        
        # Step 1: Authenticate
        auth_ok, auth_msg = self.authenticate(username, password)
        if not auth_ok:
            return False, auth_msg
        
        # Step 2: Authorize
        authz_ok, authz_msg = self.authorize(username, action)
        return authz_ok, authz_msg
    
    def _log_audit(self, event_type, username, details):
        """Log access events for auditing"""
        self.audit_log.append({
            'timestamp': datetime.now(),
            'event_type': event_type,
            'username': username,
            'details': details
        })
    
    def get_audit_report(self):
        """Generate audit report"""
        return self.audit_log

# Usage
rbac = SimpleRBACACSystem()

# Register users
rbac.register_user('alice', 'pass123', Role.ADMIN)
rbac.register_user('bob', 'pass456', Role.USER)
rbac.register_user('charlie', 'pass789', Role.GUEST)

# Test access
ok, msg = rbac.perform_action('alice', 'pass123', 'delete')
print(f"Alice delete: {ok}, {msg}")  # True, allowed

ok, msg = rbac.perform_action('bob', 'pass456', 'delete')
print(f"Bob delete: {ok}, {msg}")  # False, not allowed

ok, msg = rbac.perform_action('charlie', 'pass789', 'read')
print(f"Charlie read: {ok}, {msg}")  # True, allowed
```

### Example 2: Production-Grade Access Control

```python
import hashlib
from dataclasses import dataclass
from typing import Set, Dict
from datetime import datetime, timedelta
import json

@dataclass
class User:
    username: str
    password_hash: str
    role: str
    enabled: bool = True
    created_at: datetime = None
    last_login: datetime = None

class ProductionAccessControl:
    """Enterprise-grade access control system"""
    
    def __init__(self):
        self.users: Dict[str, User] = {}
        self.roles: Dict[str, Set[str]] = {}
        self.access_log = []
        self.failed_logins: Dict[str, int] = {}
        self.lockout_duration = 15  # minutes
    
    def hash_password(self, password):
        """Hash password using SHA256"""
        return hashlib.sha256(password.encode()).hexdigest()
    
    def register_user(self, username, password, role):
        """Register user with hashed password"""
        if username in self.users:
            return False, "Username already exists"
        
        user = User(
            username=username,
            password_hash=self.hash_password(password),
            role=role,
            created_at=datetime.now()
        )
        
        self.users[username] = user
        self._log(f"User registered: {username} with role {role}", "REGISTRATION")
        return True, "User registered successfully"
    
    def add_role(self, role_name, permissions):
        """Add a role with permissions"""
        self.roles[role_name] = set(permissions)
    
    def authenticate(self, username, password, context=None):
        """
        Authenticate user
        context: {'ip': '1.2.3.4', 'user_agent': '...', etc}
        """
        
        # Check if user exists
        if username not in self.users:
            self._log(f"Failed login: user {username} not found", "AUTH_FAILED")
            return False, "Invalid credentials"
        
        user = self.users[username]
        
        # Check if account is enabled
        if not user.enabled:
            self._log(f"Failed login: user {username} disabled", "AUTH_FAILED")
            return False, "Account is disabled"
        
        # Check if locked out
        if username in self.failed_logins:
            lockout_time = self.failed_logins[username]['locked_until']
            if datetime.now() < lockout_time:
                remaining = (lockout_time - datetime.now()).total_seconds() / 60
                return False, f"Account locked. Try again in {remaining:.0f} minutes"
        
        # Verify password
        password_hash = self.hash_password(password)
        if user.password_hash != password_hash:
            # Record failed attempt
            if username not in self.failed_logins:
                self.failed_logins[username] = {'count': 0, 'locked_until': None}
            
            self.failed_logins[username]['count'] += 1
            
            # Lock account after 5 failed attempts
            if self.failed_logins[username]['count'] >= 5:
                lockout_until = datetime.now() + timedelta(minutes=self.lockout_duration)
                self.failed_logins[username]['locked_until'] = lockout_until
                self._log(f"Account locked: {username} (too many failed attempts)", "AUTH_FAILED")
                return False, "Account locked due to too many failed attempts"
            
            self._log(f"Failed login attempt: {username}", "AUTH_FAILED")
            return False, "Invalid credentials"
        
        # Success
        user.last_login = datetime.now()
        if username in self.failed_logins:
            del self.failed_logins[username]  # Reset failed attempts
        
        self._log(f"Successful login: {username} from {context}", "AUTH_SUCCESS")
        return True, "Authentication successful"
    
    def authorize(self, username, required_permission):
        """Check if user has permission"""
        if username not in self.users:
            return False, "User not found"
        
        user = self.users[username]
        role_permissions = self.roles.get(user.role, set())
        
        # Check wildcard permissions
        if '*' in role_permissions or required_permission in role_permissions:
            self._log(f"Access granted to {username}: {required_permission}", "AUTHZ_GRANTED")
            return True, "Permission granted"
        
        self._log(f"Access denied to {username}: {required_permission}", "AUTHZ_DENIED")
        return False, "Permission denied"
    
    def check_access(self, username, password, required_permission, context=None):
        """Complete access check: auth + authz"""
        
        # Authenticate
        auth_ok, auth_msg = self.authenticate(username, password, context)
        if not auth_ok:
            return False, auth_msg
        
        # Authorize
        authz_ok, authz_msg = self.authorize(username, required_permission)
        return authz_ok, authz_msg
    
    def _log(self, message, event_type):
        """Log access events"""
        self.access_log.append({
            'timestamp': datetime.now(),
            'event_type': event_type,
            'message': message
        })
    
    def export_audit_log(self, filename='audit.json'):
        """Export audit log to file"""
        with open(filename, 'w') as f:
            json.dump([
                {
                    'timestamp': entry['timestamp'].isoformat(),
                    'event_type': entry['event_type'],
                    'message': entry['message']
                }
                for entry in self.access_log
            ], f, indent=2)
        
        return f"Audit log exported to {filename}"

# Usage
ac = ProductionAccessControl()

# Setup roles
ac.add_role('admin', ['read', 'write', 'delete', 'manage_users', '*'])
ac.add_role('editor', ['read', 'write'])
ac.add_role('viewer', ['read'])

# Register users
ac.register_user('alice', 'SecurePass123!', 'admin')
ac.register_user('bob', 'BobPass456!', 'editor')
ac.register_user('charlie', 'CharliePass789!', 'viewer')

# Test access
ok, msg = ac.check_access('alice', 'SecurePass123!', 'delete')
print(f"Alice delete: {ok}")  # True

ok, msg = ac.check_access('bob', 'BobPass456!', 'delete')
print(f"Bob delete: {ok}")  # False

# Export audit log
ac.export_audit_log()
```

---

## REAL-WORLD SCENARIOS

### Scenario 1: SaaS Platform

**Problem**: Multiple customers, each with different user roles

**Solution**:
```
Customer A:
├─ CEO (all permissions)
├─ Manager (read + write)
└─ Developer (read-only)

Customer B:
├─ Owner (all permissions)
├─ Employee (limited write)
└─ Contractor (read + specific resources)

Implementation: RBAC with per-customer role definitions
```

### Scenario 2: Healthcare System

**Problem**: HIPAA compliance requires granular access control

**Solution**:
```
Access to patient record requires:
1. User identification (MFA)
2. Valid license verification
3. Patient consent
4. Appropriate professional role
5. Need-to-know justification
6. All accesses logged for audit

Implementation: ABAC with comprehensive audit trail
```

### Scenario 3: Financial Institution

**Problem**: Protect against insider threats

**Solution**:
```
Large transactions require:
1. Multiple approvers
2. Different approval authorities (no single person approves all)
3. Separation of duties (person requesting ≠ person approving)
4. Time-based restrictions (business hours only)
5. Real-time monitoring for anomalies
6. Comprehensive audit trail

Implementation: Advanced delegation + context-aware controls
```

---

## Summary & Checklist

### Access Control Checklist

- [ ] User authentication (passwords hashed, MFA available)
- [ ] Role definition (clear roles with specific permissions)
- [ ] Permission assignment (role-permission mapping)
- [ ] Least privilege principle (grant minimum necessary)
- [ ] Separation of duties (critical functions split)
- [ ] Time-based controls (business hours, access windows)
- [ ] Data-level access control (row/record level)
- [ ] Audit logging (all access decisions logged)
- [ ] Regular access reviews (verify permissions still appropriate)
- [ ] Incident response plan (for security breaches)
- [ ] Compliance requirements (GDPR, HIPAA, SOC2)
- [ ] Emergency access procedures (break-glass access)

### Key Takeaways

1. **Defense in Depth**: Multiple layers of protection
2. **Least Privilege**: Grant minimum necessary access
3. **Audit Everything**: Log all access decisions
4. **Context Matters**: Consider who, what, when, where
5. **Assume Breach**: Design for worst case scenario

---

**Next**: [MINI_PROJECT_Security_Chatbot.md](MINI_PROJECT_Security_Chatbot.md)
