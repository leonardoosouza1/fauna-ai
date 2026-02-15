
import { io, Socket } from 'socket.io-client';

// Use environment variable or default to localhost
const SOCKET_URL = import.meta.env.VITE_API_URL || 'http://localhost:8765';

class SocketService {
  private socket: Socket | null = null;
  private static instance: SocketService;

  private constructor() {}

  public static getInstance(): SocketService {
    if (!SocketService.instance) {
      SocketService.instance = new SocketService();
    }
    return SocketService.instance;
  }

  public connect(): void {
    if (this.socket?.connected) return;

    this.socket = io(SOCKET_URL, {
      transports: ['websocket'],
      reconnectionAttempts: 5,
    });

    this.socket.on('connect', () => {
      console.log('Connected to simulation server:', this.socket?.id);
    });

    this.socket.on('disconnect', () => {
      console.log('Disconnected from simulation server');
    });

    this.socket.on('connect_error', (err) => {
      console.error('Connection error:', err);
    });
  }

  public disconnect(): void {
    if (this.socket) {
      this.socket.disconnect();
      this.socket = null;
    }
  }

  public on(event: string, callback: (data: unknown) => void): void {
    this.socket?.on(event, callback);
  }

  public off(event: string, callback?: (data: unknown) => void): void {
    this.socket?.off(event, callback);
  }

  public emit(event: string, data?: unknown): void {
    this.socket?.emit(event, data);
  }

  public isConnected(): boolean {
    return this.socket?.connected || false;
  }
}

export const socketService = SocketService.getInstance();
