import socket
import os
import base64
import json
import struct
from datetime import datetime
import time
import signal
import sys
import configparser
import threading

class NetworkImageReceiver:
    def __init__(self, config_file="receiver_config.ini"):
        self.host = '0.0.0.0'  # Listen on ALL network interfaces
        self.port = 5000
        self.save_folder = "seed"
        self.server_running = False
        self.server_socket = None
        self.config_file = config_file
        self.discovery_port = 5001
        self.connection_count = 0
        
        # Load configuration
        self.load_config()
        
        # Create save folder
        os.makedirs(self.save_folder, exist_ok=True)
        
        # Setup signal handlers
        signal.signal(signal.SIGINT, self.signal_handler)
        signal.signal(signal.SIGTERM, self.signal_handler)
    
    def load_config(self):
        """Load configuration from file"""
        config = configparser.ConfigParser()
        if os.path.exists(self.config_file):
            config.read(self.config_file)
            if config.has_section("Settings"):
                self.port = config.getint("Settings", "port", fallback=5000)
                self.save_folder = config.get("Settings", "save_folder", fallback="received_images")
    
    def save_config(self):
        """Save current configuration"""
        config = configparser.ConfigParser()
        if not config.has_section("Settings"):
            config.add_section("Settings")
        config.set("Settings", "port", str(self.port))
        config.set("Settings", "save_folder", self.save_folder)
        
        with open(self.config_file, 'w') as f:
            config.write(f)
    
    def signal_handler(self, signum, frame):
        """Handle shutdown signals"""
        print("\n🛑 Shutting down...")
        self.stop_server()
        sys.exit(0)
    
    def log(self, message, level="INFO"):
        """Log message with timestamp"""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        print(f"[{timestamp}] [{level}] {message}")
        
        # Also write to log file
        try:
            with open("receiver_log.txt", "a") as log_file:
                log_file.write(f"[{timestamp}] [{level}] {message}\n")
        except:
            pass
    
    def get_local_ips(self):
        """Get all local IP addresses"""
        ips = []
        try:
            hostname = socket.gethostname()
            # Get all IP addresses
            for ip in socket.gethostbyname_ex(hostname)[2]:
                ips.append(ip)
            
            # Also get broadcast addresses
            for ip in ips:
                if ip.startswith('192.168.'):
                    ips.append('192.168.255.255')
                elif ip.startswith('10.'):
                    ips.append('10.255.255.255')
                elif ip.startswith('172.'):
                    ips.append('172.31.255.255')
        except:
            ips.append('127.0.0.1')
        
        return list(set(ips))  # Remove duplicates
    
    def start_discovery_service(self):
        """Start UDP discovery service to respond to sender queries"""
        try:
            self.discovery_socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self.discovery_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self.discovery_socket.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
            self.discovery_socket.bind(('', self.discovery_port))
            self.discovery_socket.settimeout(1)
            
            self.log(f"🔍 Discovery service active on port {self.discovery_port}")
            
            while self.server_running:
                try:
                    data, addr = self.discovery_socket.recvfrom(1024)
                    message = json.loads(data.decode())
                    
                    if message.get('type') == 'discovery':
                        # Respond with receiver info
                        response = {
                            'type': 'discovery_response',
                            'status': 'online',
                            'port': self.port,
                            'name': socket.gethostname(),
                            'timestamp': datetime.now().isoformat()
                        }
                        self.discovery_socket.sendto(json.dumps(response).encode(), addr)
                        self.log(f"📡 Responded to discovery from {addr[0]}")
                        
                except socket.timeout:
                    continue
                except Exception as e:
                    if self.server_running:
                        self.log(f"Discovery error: {e}", "WARNING")
                        
        except Exception as e:
            self.log(f"Failed to start discovery service: {e}", "WARNING")
    
    def start_server(self):
        """Start the main server"""
        if self.server_running:
            return
        
        try:
            # Create main server socket
            self.server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self.server_socket.bind((self.host, self.port))
            self.server_socket.listen(10)  # Allow up to 10 pending connections
            
            self.server_running = True
            
            # Get all local IPs for display
            local_ips = self.get_local_ips()
            
            self.log("=" * 70)
            self.log("🚁 NETWORK IMAGE RECEIVER - READY")
            self.log("=" * 70)
            self.log(f"✅ Server listening on ALL interfaces (0.0.0.0:{self.port})")
            self.log(f"📡 Available on these IP addresses:")
            for ip in local_ips:
                self.log(f"   → {ip}:{self.port}")
            self.log(f"💾 Saving images to: {os.path.abspath(self.save_folder)}")
            self.log(f"🔍 Discovery port: {self.discovery_port}")
            self.log("=" * 70)
            self.log("Waiting for incoming images from drone...")
            self.log("Press Ctrl+C to stop\n")
            
            # Start discovery service in background
            discovery_thread = threading.Thread(target=self.start_discovery_service, daemon=True)
            discovery_thread.start()
            
            # Start listening for connections
            self.listen_for_connections()
            
        except Exception as e:
            self.log(f"❌ Failed to start server: {e}", "ERROR")
            self.stop_server()
    
    def listen_for_connections(self):
        """Main connection listening loop"""
        while self.server_running:
            try:
                self.server_socket.settimeout(1.0)
                client, addr = self.server_socket.accept()
                self.connection_count += 1
                self.log(f"📡 Connection #{self.connection_count} from: {addr[0]}:{addr[1]}")
                
                # Handle client in separate thread
                client_thread = threading.Thread(target=self.handle_client, args=(client, addr))
                client_thread.daemon = True
                client_thread.start()
                
            except socket.timeout:
                continue
            except Exception as e:
                if self.server_running:
                    self.log(f"❌ Connection error: {e}", "ERROR")
    
    def handle_client(self, client, addr):
        """Handle individual client connection"""
        try:
            # Receive image data
            self.receive_image(client, addr)
        except Exception as e:
            self.log(f"Error handling client {addr[0]}: {e}", "ERROR")
        finally:
            client.close()
    
    def receive_image(self, client, addr):
        """Receive and save image"""
        try:
            # Receive message length
            raw_length = client.recv(4)
            if not raw_length:
                self.log(f"No data from {addr[0]}", "WARNING")
                return
            
            msg_len = struct.unpack('!I', raw_length)[0]
            
            # Receive data
            data = b''
            while len(data) < msg_len:
                packet = client.recv(msg_len - len(data))
                if not packet:
                    self.log(f"Incomplete data from {addr[0]}", "WARNING")
                    return
                data += packet
            
            # Parse image info
            image_info = json.loads(data.decode())
            image_data = base64.b64decode(image_info['image_data'])
            
            # Create filename with timestamp and source IP
            name, ext = os.path.splitext(image_info['filename'])
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            source_ip = addr[0].replace('.', '_')
            filename = f"{name}_{timestamp}_from_{source_ip}{ext}"
            
            # Save to directory
            save_path = os.path.join(self.save_folder, filename)
            
            with open(save_path, 'wb') as f:
                f.write(image_data)
            
            # Send confirmation
            client.send(b"SAVED")
            
            # Log success
            file_size_mb = image_info['filesize'] / (1024 * 1024)
            self.log(f"✅ RECEIVED IMAGE:")
            self.log(f"   📁 Original: {image_info['filename']}")
            self.log(f"   💾 Saved as: {filename}")
            self.log(f"   📊 Size: {file_size_mb:.2f} MB")
            self.log(f"   📡 From: {addr[0]}")
            self.log(f"   📂 Location: {save_path}")
            self.log("-" * 50)
            
            # Save receipt
            self.save_receipt(image_info, filename, save_path, addr[0])
            
        except Exception as e:
            self.log(f"❌ Error receiving image: {e}", "ERROR")
            try:
                client.send(b"ERROR")
            except:
                pass
    
    def save_receipt(self, image_info, saved_filename, save_path, source_ip):
        """Save receipt information"""
        receipt = {
            'timestamp': datetime.now().isoformat(),
            'original_filename': image_info['filename'],
            'saved_filename': saved_filename,
            'save_path': save_path,
            'file_size_bytes': image_info['filesize'],
            'source_ip': source_ip,
            'drone_id': image_info.get('drone_id', 'unknown')
        }
        
        receipt_file = os.path.join(self.save_folder, "receipts.json")
        try:
            if os.path.exists(receipt_file):
                with open(receipt_file, 'r') as f:
                    receipts = json.load(f)
            else:
                receipts = []
            
            receipts.append(receipt)
            
            with open(receipt_file, 'w') as f:
                json.dump(receipts, f, indent=2)
        except Exception as e:
            self.log(f"⚠️ Could not save receipt: {e}", "WARNING")
    
    def stop_server(self):
        """Stop the server"""
        self.server_running = False
        if self.server_socket:
            self.server_socket.close()
        if hasattr(self, 'discovery_socket'):
            self.discovery_socket.close()
        
        self.log("🛑 Server stopped")
        total_images = self.get_image_count()
        total_size = self.get_total_size()
        self.log(f"📊 Total images received: {total_images}")
        self.log(f"💾 Total size: {total_size:.2f} MB")
        self.log(f"📡 Total connections: {self.connection_count}")
    
    def get_image_count(self):
        """Get count of received images"""
        count = 0
        if os.path.exists(self.save_folder):
            for filename in os.listdir(self.save_folder):
                if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.gif', '.bmp')):
                    count += 1
        return count
    
    def get_total_size(self):
        """Get total size in MB"""
        total = 0
        if os.path.exists(self.save_folder):
            for filename in os.listdir(self.save_folder):
                if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.gif', '.bmp')):
                    filepath = os.path.join(self.save_folder, filename)
                    total += os.path.getsize(filepath)
        return total / (1024 * 1024)
    
    def run(self):
        """Main run method"""
        self.start_server()

if __name__ == "__main__":
    # Create and run receiver
    receiver = NetworkImageReceiver()
    
    try:
        receiver.run()
    except KeyboardInterrupt:
        print("\n\n👋 Shutting down...")
        receiver.stop_server()
    except Exception as e:
        print(f"❌ Fatal error: {e}")
        receiver.stop_server()
