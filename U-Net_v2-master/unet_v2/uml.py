import graphviz


def generate_architecture_diagram():
    """Generate system architecture diagram"""
    dot = graphviz.Digraph('System Architecture', format='png')
    dot.attr(rankdir='TB', nodesep='0.8')

    # Frontend Layer
    with dot.subgraph(name='cluster_frontend') as c:
        c.attr(label='Frontend Layer', style='filled', color='lightblue')
        c.node('vue', 'Vue Framework')
        c.node('components', 'Components')
        c.node('views', 'Views')
        c.node('router', 'Router')
        c.node('api', 'API Module')
        c.node('utils', 'Utils')
        c.node('assets', 'Assets')

        c.edge('vue', 'components')
        c.edge('vue', 'views')
        c.edge('vue', 'router')
        c.edge('views', 'components')
        c.edge('views', 'api')
        c.edge('api', 'utils')
        c.edge('views', 'assets')

    # API Layer
    with dot.subgraph(name='cluster_api') as c:
        c.attr(label='API Layer', style='filled', color='lightgreen')
        c.node('user_api', 'User APIs')
        c.node('admin_api', 'Admin APIs')
        c.node('message_api', 'Message APIs')

        c.edge('user_api', 'admin_api', style='dashed')
        c.edge('user_api', 'message_api', style='dashed')

    # Backend Service Layer
    with dot.subgraph(name='cluster_service') as c:
        c.attr(label='Backend Service Layer', style='filled', color='lightyellow')
        c.node('user_service', 'User Service')
        c.node('admin_service', 'Admin Service')
        c.node('bike_service', 'Bike Service')
        c.node('order_service', 'Order Service')
        c.node('message_service', 'Message Service')

        c.edge('user_service', 'order_service')
        c.edge('admin_service', 'user_service', style='dashed')
        c.edge('admin_service', 'bike_service', style='dashed')
        c.edge('bike_service', 'order_service')
        c.edge('user_service', 'message_service')

    # Data Storage Layer
    with dot.subgraph(name='cluster_data') as c:
        c.attr(label='Data Storage Layer', style='filled', color='lightsalmon')
        c.node('user_db', 'User Database')
        c.node('bike_db', 'Bike Database')
        c.node('order_db', 'Order Database')
        c.node('message_db', 'Message Database')

    # Connections between layers
    dot.edge('api', 'user_api')
    dot.edge('api', 'admin_api')
    dot.edge('api', 'message_api')

    dot.edge('user_api', 'user_service')
    dot.edge('admin_api', 'admin_service')
    dot.edge('message_api', 'message_service')

    dot.edge('user_service', 'user_db')
    dot.edge('admin_service', 'user_db', style='dashed')
    dot.edge('bike_service', 'bike_db')
    dot.edge('order_service', 'order_db')
    dot.edge('message_service', 'message_db')

    dot.render('architecture_diagram', view=False)
    return 'architecture_diagram.png'


def generate_business_flow_diagrams():
    """Generate three business flow diagrams"""
    diagrams = []

    # 1. Bike Rental Flow
    dot1 = graphviz.Digraph('Bike Rental Flow', format='png')
    dot1.attr(rankdir='LR', nodesep='0.8')

    dot1.node('user', 'User', shape='box')
    dot1.node('home_page', 'Home Page', shape='box')
    dot1.node('locate', 'Locate/Input Address', shape='box')
    dot1.node('show_bikes', 'Show Nearby Bikes', shape='box')
    dot1.node('input_code', 'Input Bike Code', shape='box')
    dot1.node('check_status', 'Check Bike Status', shape='diamond')
    dot1.node('start_ride', 'Start Ride', shape='box')
    dot1.node('end_ride', 'End Ride', shape='box')
    dot1.node('calculate_fee', 'Calculate Fee', shape='box')
    dot1.node('deduct', 'Deduct Fee', shape='box')
    dot1.node('complete', 'Complete Order', shape='box')
    dot1.node('error', 'Show Error', shape='box')

    dot1.edge('user', 'home_page')
    dot1.edge('home_page', 'locate')
    dot1.edge('locate', 'show_bikes')
    dot1.edge('show_bikes', 'input_code')
    dot1.edge('input_code', 'check_status')
    dot1.edge('check_status', 'start_ride', label='Available')
    dot1.edge('check_status', 'error', label='Unavailable')
    dot1.edge('start_ride', 'end_ride')
    dot1.edge('end_ride', 'calculate_fee')
    dot1.edge('calculate_fee', 'deduct')
    dot1.edge('deduct', 'complete')

    dot1.render('bike_rental_flow', view=False)
    diagrams.append('bike_rental_flow.png')

    # 2. Recharge Flow
    dot2 = graphviz.Digraph('Recharge Flow', format='png')
    dot2.attr(rankdir='LR', nodesep='0.8')

    dot2.node('user', 'User', shape='box')
    dot2.node('profile', 'Profile', shape='box')
    dot2.node('recharge_btn', 'Click Recharge', shape='box')
    dot2.node('enter_amount', 'Enter Amount', shape='box')
    dot2.node('input_captcha', 'Input Captcha', shape='box')
    dot2.node('check_captcha', 'Verify Captcha', shape='diamond')
    dot2.node('process_payment', 'Process Payment', shape='box')
    dot2.node('update_balance', 'Update Balance', shape='box')
    dot2.node('success', 'Show Success', shape='box')
    dot2.node('error', 'Show Error', shape='box')

    dot2.edge('user', 'profile')
    dot2.edge('profile', 'recharge_btn')
    dot2.edge('recharge_btn', 'enter_amount')
    dot2.edge('enter_amount', 'input_captcha')
    dot2.edge('input_captcha', 'check_captcha')
    dot2.edge('check_captcha', 'process_payment', label='Correct')
    dot2.edge('check_captcha', 'error', label='Wrong')
    dot2.edge('process_payment', 'update_balance')
    dot2.edge('update_balance', 'success')

    dot2.render('recharge_flow', view=False)
    diagrams.append('recharge_flow.png')

    # 3. Message Handling Flow
    dot3 = graphviz.Digraph('Message Handling Flow', format='png')
    dot3.attr(rankdir='LR', nodesep='0.8')

    dot3.node('admin', 'Admin', shape='box')
    dot3.node('sys_manage', 'System Management', shape='box')
    dot3.node('view_messages', 'View Messages', shape='box')
    dot3.node('select_msg', 'Select Message', shape='box')
    dot3.node('reply_msg', 'Reply Message', shape='box')
    dot3.node('submit_reply', 'Submit Reply', shape='box')
    dot3.node('store_reply', 'Store Reply', shape='box')
    dot3.node('notify_user', 'Notify User', shape='box')
    dot3.node('complete', 'Complete', shape='box')

    dot3.edge('admin', 'sys_manage')
    dot3.edge('sys_manage', 'view_messages')
    dot3.edge('view_messages', 'select_msg')
    dot3.edge('select_msg', 'reply_msg')
    dot3.edge('reply_msg', 'submit_reply')
    dot3.edge('submit_reply', 'store_reply')
    dot3.edge('store_reply', 'notify_user')
    dot3.edge('notify_user', 'complete')

    dot3.render('message_handling_flow', view=False)
    diagrams.append('message_handling_flow.png')

    return diagrams


def generate_data_model_diagrams():
    """Generate database model diagrams"""
    diagrams = []

    # 1. User Database Model
    dot1 = graphviz.Digraph('User Database Model', format='png')
    dot1.attr(rankdir='LR', nodesep='0.8')

    with dot1.subgraph(name='cluster_user') as c:
        c.attr(label='User Table (user)', style='filled', color='lightblue')
        c.node('u1', 'uid: INT (PK)')
        c.node('u2', 'uname: VARCHAR')
        c.node('u3', 'utel: VARCHAR')
        c.node('u4', 'password: VARCHAR')
        c.node('u5', 'account: DECIMAL')
        c.node('u6', 'score: INT')
        c.node('u7', 'in_blacklist: BOOLEAN')
        c.node('u8', 'introduce: TEXT')
        c.node('u9', 'created_at: DATETIME')

    with dot1.subgraph(name='cluster_admin') as c:
        c.attr(label='Admin Table (admin)', style='filled', color='lightgreen')
        c.node('a1', 'aid: INT (PK)')
        c.node('a2', 'aname: VARCHAR')
        c.node('a3', 'atel: VARCHAR')
        c.node('a4', 'password: VARCHAR')
        c.node('a5', 'avatar: VARCHAR')
        c.node('a6', 'created_at: DATETIME')

    dot1.render('user_database_model', view=False)
    diagrams.append('user_database_model.png')

    # 2. Bike Database Model
    dot2 = graphviz.Digraph('Bike Database Model', format='png')
    dot2.attr(rankdir='LR', nodesep='0.8')

    with dot2.subgraph(name='cluster_bike') as c:
        c.attr(label='Bike Table (bike)', style='filled', color='lightyellow')
        c.node('b1', 'bid: INT (PK)')
        c.node('b2', 'code: VARCHAR')
        c.node('b3', 'status: ENUM')
        c.node('b4', 'battery: INT')
        c.node('b5', 'longitude: DECIMAL')
        c.node('b6', 'latitude: DECIMAL')
        c.node('b7', 'maintenance: BOOLEAN')
        c.node('b8', 'created_at: DATETIME')
        c.node('b9', 'updated_at: DATETIME')

    with dot2.subgraph(name='cluster_station') as c:
        c.attr(label='Station Table (station)', style='filled', color='lightpink')
        c.node('s1', 'sid: INT (PK)')
        c.node('s2', 'name: VARCHAR')
        c.node('s3', 'longitude: DECIMAL')
        c.node('s4', 'latitude: DECIMAL')
        c.node('s5', 'capacity: INT')
        c.node('s6', 'available: INT')

    dot2.render('bike_database_model', view=False)
    diagrams.append('bike_database_model.png')

    # 3. Order Database Model
    dot3 = graphviz.Digraph('Order Database Model', format='png')
    dot3.attr(rankdir='LR', nodesep='0.8')

    with dot3.subgraph(name='cluster_order') as c:
        c.attr(label='Order Table (order)', style='filled', color='lightgrey')
        c.node('o1', 'oid: INT (PK)')
        c.node('o2', 'uid: INT (FK)')
        c.node('o3', 'bid: INT (FK)')
        c.node('o4', 'start_time: DATETIME')
        c.node('o5', 'end_time: DATETIME')
        c.node('o6', 'start_location: VARCHAR')
        c.node('o7', 'end_location: VARCHAR')
        c.node('o8', 'cost: DECIMAL')
        c.node('o9', 'status: ENUM')

    with dot3.subgraph(name='cluster_payment') as c:
        c.attr(label='Payment Table (payment)', style='filled', color='lightcyan')
        c.node('p1', 'pid: INT (PK)')
        c.node('p2', 'uid: INT (FK)')
        c.node('p3', 'amount: DECIMAL')
        c.node('p4', 'time: DATETIME')
        c.node('p5', 'method: VARCHAR')
        c.node('p6', 'status: ENUM')

    dot3.edge('o2', 'p2', label='Relation')

    dot3.render('order_database_model', view=False)
    diagrams.append('order_database_model.png')

    # 4. Message Database Model
    dot4 = graphviz.Digraph('Message Database Model', format='png')
    dot4.attr(rankdir='LR', nodesep='0.8')

    with dot4.subgraph(name='cluster_message') as c:
        c.attr(label='Message Table (message)', style='filled', color='lightcoral')
        c.node('m1', 'mid: INT (PK)')
        c.node('m2', 'uid: INT (FK)')
        c.node('m3', 'content: TEXT')
        c.node('m4', 'time: DATETIME')
        c.node('m5', 'status: ENUM')
        c.node('m6', 'reply: TEXT')
        c.node('m7', 'reply_time: DATETIME')
        c.node('m8', 'aid: INT (FK)')

    dot4.render('message_database_model', view=False)
    diagrams.append('message_database_model.png')

    return diagrams


if __name__ == "__main__":
    # Generate architecture diagram
    arch_diagram = generate_architecture_diagram()
    print(f"Architecture diagram generated: {arch_diagram}")

    # Generate business flow diagrams
    flow_diagrams = generate_business_flow_diagrams()
    for i, diagram in enumerate(flow_diagrams, 1):
        print(f"Business flow diagram {i} generated: {diagram}")

    # Generate data model diagrams
    data_diagrams = generate_data_model_diagrams()
    for i, diagram in enumerate(data_diagrams, 1):
        print(f"Data model diagram {i} generated: {diagram}")