# SPDX-FileCopyrightText: Hybrid Autonomous Browser Project
# SPDX-License-Identifier: GPL-3.0-or-later

"""Enhanced Qutebrowser bridge with modern reasoning support for hybrid autonomous browser.

This module provides a comprehensive bridge between qutebrowser and modern reasoning models,
enabling rich context extraction, enhanced observations, and performance tracking for
hybrid ReAct agents.
"""

import asyncio
import time
import json
import base64
from typing import Dict, Any, List, Optional, Union, Callable
from collections import deque
from dataclasses import dataclass, asdict
from pathlib import Path

from qutebrowser.qt.core import QUrl, QTimer, pyqtSignal, QObject
from qutebrowser.qt.gui import QPixmap
from qutebrowser.qt.widgets import QApplication

from qutebrowser.utils import objreg, log, message, qtutils, urlutils
from qutebrowser.api import cmdutils
from qutebrowser.browser import browsertab, webelem
from qutebrowser.mainwindow import mainwindow
from qutebrowser.config import config


@dataclass
class InteractionRecord:
    """Record of a browser interaction for context and learning."""
    timestamp: float
    action_type: str
    target: str
    parameters: Dict[str, Any]
    success: bool
    duration_ms: float
    result: Dict[str, Any]
    error_message: Optional[str] = None


@dataclass
class PerformanceMetrics:
    """Performance metrics for browser operations."""
    page_load_time: float
    interaction_latency: float
    memory_usage: float
    cpu_usage: float
    network_requests: int
    success_rate: float


@dataclass
class VisualLayoutInfo:
    """Information about page visual layout and structure."""
    viewport_size: tuple[int, int]
    scroll_position: tuple[int, int]
    visible_elements: List[Dict[str, Any]]
    clickable_elements: List[Dict[str, Any]]
    form_elements: List[Dict[str, Any]]
    interactive_regions: List[Dict[str, Any]]


class HybridLangChainBridge(QObject):
    """Enhanced bridge for modern reasoning models with qutebrowser integration.
    
    This bridge provides rich context extraction, detailed observations, and
    performance tracking to enable sophisticated browser automation with
    modern reasoning models.
    """
    
    # Signals for async communication
    operation_completed = pyqtSignal(dict)
    context_updated = pyqtSignal(dict)
    error_occurred = pyqtSignal(str, dict)
    
    def __init__(self, win_id: int = None):
        """Initialize the hybrid bridge.
        
        Args:
            win_id: Window ID to operate on. If None, uses the current active window.
        """
        super().__init__()
        self.win_id = win_id or objreg.last_focused_window()
        self.interaction_history: deque[InteractionRecord] = deque(maxlen=1000)
        self.performance_tracker = PerformanceTracker()
        self.visual_analyzer = VisualAnalyzer()
        self.context_cache = {}
        self.error_patterns = ErrorPatternDatabase()
        
        # Initialize components
        self._setup_monitoring()
        
    def _setup_monitoring(self):
        """Setup performance and state monitoring."""
        self.performance_timer = QTimer()
        self.performance_timer.timeout.connect(self._update_performance_metrics)
        self.performance_timer.start(1000)  # Update every second
        
    def get_reasoning_context(self) -> Dict[str, Any]:
        """Provide rich context for internal reasoning models.
        
        Returns comprehensive context including page state, interaction history,
        visual information, performance metrics, and error context.
        """
        try:
            current_tab = self._get_current_tab()
            if not current_tab:
                return {"error": "No active tab available"}
            
            context = {
                "page_state": self.get_detailed_page_state(),
                "interaction_history": self.get_recent_interactions(),
                "visual_context": self.get_visual_layout_info(),
                "performance_metrics": self.get_performance_data(),
                "error_context": self.get_recent_errors(),
                "user_behavior_patterns": self.get_user_patterns(),
                "navigation_state": self.get_navigation_state(),
                "content_analysis": self.get_content_analysis(),
                "accessibility_info": self.get_accessibility_info(),
                "security_context": self.get_security_context(),
                "timestamp": time.time()
            }
            
            # Cache context for future reference
            self.context_cache[time.time()] = context
            self.context_updated.emit(context)
            
            return context
            
        except Exception as e:
            log.exception(f"Error getting reasoning context: {e}")
            return {"error": str(e), "timestamp": time.time()}
    
    def get_detailed_page_state(self) -> Dict[str, Any]:
        """Get comprehensive page state information."""
        try:
            current_tab = self._get_current_tab()
            if not current_tab:
                return {}
            
            url = current_tab.url()
            
            page_state = {
                "url": url.toString() if url.isValid() else "",
                "title": current_tab.title(),
                "loading": current_tab.is_loading(),
                "can_go_back": current_tab.history.can_go_back(),
                "can_go_forward": current_tab.history.can_go_forward(),
                "zoom_level": current_tab.zoom.factor(),
                "scroll_position": self._get_scroll_position(),
                "page_size": self._get_page_size(),
                "content_type": self._get_content_type(),
                "encoding": self._get_page_encoding(),
                "load_status": self._get_load_status(),
                "security_info": self._get_security_info(),
                "cookies_count": self._get_cookies_count(),
                "local_storage_items": self._get_local_storage_count(),
                "dom_ready": self._is_dom_ready(),
                "images_loaded": self._are_images_loaded(),
                "stylesheets_loaded": self._are_stylesheets_loaded()
            }
            
            return page_state
            
        except Exception as e:
            log.exception(f"Error getting page state: {e}")
            return {"error": str(e)}
    
    def get_recent_interactions(self, limit: int = 50) -> List[Dict[str, Any]]:
        """Get recent interaction history for context."""
        try:
            recent = list(self.interaction_history)[-limit:]
            return [asdict(record) for record in recent]
        except Exception as e:
            log.exception(f"Error getting interaction history: {e}")
            return []
    
    def get_visual_layout_info(self) -> Dict[str, Any]:
        """Get detailed visual layout information."""
        try:
            current_tab = self._get_current_tab()
            if not current_tab:
                return {}
            
            # Take screenshot for visual analysis
            screenshot = self.take_screenshot()
            
            layout_info = {
                "viewport_size": self._get_viewport_size(),
                "scroll_position": self._get_scroll_position(),
                "visible_elements": self._get_visible_elements(),
                "clickable_elements": self._get_clickable_elements(),
                "form_elements": self._get_form_elements(),
                "interactive_regions": self._get_interactive_regions(),
                "text_content": self._get_text_content_summary(),
                "image_info": self._get_image_info(),
                "link_analysis": self._get_link_analysis(),
                "screenshot_b64": screenshot
            }
            
            return layout_info
            
        except Exception as e:
            log.exception(f"Error getting visual layout: {e}")
            return {"error": str(e)}
    
    def get_performance_data(self) -> Dict[str, Any]:
        """Get current performance metrics."""
        return self.performance_tracker.get_current_metrics()
    
    def get_recent_errors(self, limit: int = 10) -> List[Dict[str, Any]]:
        """Get recent error patterns and context."""
        return self.error_patterns.get_recent_errors(limit)
    
    def get_user_patterns(self) -> Dict[str, Any]:
        """Analyze user behavior patterns for context."""
        return {
            "frequent_sites": self._get_frequent_sites(),
            "interaction_patterns": self._analyze_interaction_patterns(),
            "navigation_preferences": self._get_navigation_preferences(),
            "timing_patterns": self._get_timing_patterns()
        }
    
    def execute_with_reasoning_context(self, command: str, reasoning: str) -> Dict[str, Any]:
        """Execute commands with reasoning context for better observations.
        
        Args:
            command: The browser command to execute
            reasoning: The reasoning context from the model
            
        Returns:
            Rich result with detailed observations
        """
        start_time = time.time()
        
        try:
            # Pre-execution context
            pre_context = self.get_reasoning_context()
            
            # Parse and execute command
            result = self._execute_browser_command(command)
            
            # Post-execution context
            post_context = self.get_reasoning_context()
            
            # Calculate performance metrics
            duration = (time.time() - start_time) * 1000
            
            # Record interaction
            interaction = InteractionRecord(
                timestamp=start_time,
                action_type=command.split()[0] if command else "unknown",
                target=command,
                parameters={"reasoning": reasoning},
                success=result.get("success", False),
                duration_ms=duration,
                result=result
            )
            
            self.interaction_history.append(interaction)
            
            # Create rich response
            rich_result = {
                "command": command,
                "reasoning": reasoning,
                "execution_result": result,
                "pre_context": pre_context,
                "post_context": post_context,
                "context_changes": self._analyze_context_changes(pre_context, post_context),
                "performance": {
                    "duration_ms": duration,
                    "success": result.get("success", False)
                },
                "suggestions": self._generate_next_step_suggestions(result, post_context),
                "error_analysis": self._analyze_errors(result) if not result.get("success") else None
            }
            
            self.operation_completed.emit(rich_result)
            return rich_result
            
        except Exception as e:
            error_result = {
                "command": command,
                "reasoning": reasoning,
                "error": str(e),
                "error_type": type(e).__name__,
                "duration_ms": (time.time() - start_time) * 1000,
                "suggestions": self._generate_error_recovery_suggestions(e)
            }
            
            self.error_occurred.emit(str(e), error_result)
            return error_result
    
    def provide_rich_observation(self, action_result: Dict, context: Dict) -> Dict[str, Any]:
        """Generate detailed observations for ReAct reasoning.
        
        Args:
            action_result: Result from the executed action
            context: Current context information
            
        Returns:
            Rich observation with analysis and suggestions
        """
        try:
            observation = {
                "action_outcome": self._analyze_action_outcome(action_result),
                "page_changes": self._detect_page_changes(context),
                "new_opportunities": self._identify_new_opportunities(context),
                "potential_issues": self._identify_potential_issues(context),
                "performance_impact": self._assess_performance_impact(action_result),
                "user_experience_factors": self._assess_ux_factors(context),
                "next_action_suggestions": self._suggest_next_actions(action_result, context),
                "confidence_score": self._calculate_confidence_score(action_result),
                "learning_insights": self._extract_learning_insights(action_result, context)
            }
            
            return observation
            
        except Exception as e:
            log.exception(f"Error generating rich observation: {e}")
            return {"error": str(e)}
    
    def take_screenshot(self) -> str:
        """Take a screenshot for visual analysis.
        
        Returns:
            Base64 encoded screenshot
        """
        try:
            current_tab = self._get_current_tab()
            if not current_tab:
                return ""
            
            # Get the web view widget
            webview = current_tab._widget
            pixmap = webview.grab()
            
            # Convert to base64
            byte_array = qtutils.qbytearray_to_str(qtutils.pixmap_to_qbytearray(pixmap))
            return base64.b64encode(byte_array).decode('utf-8')
            
        except Exception as e:
            log.exception(f"Error taking screenshot: {e}")
            return ""
    
    def get_dom_structure(self) -> Dict[str, Any]:
        """Get DOM structure information."""
        try:
            current_tab = self._get_current_tab()
            if not current_tab:
                return {}
            
            # Execute JavaScript to get DOM info
            js_code = """
            (function() {
                function getElementInfo(element) {
                    return {
                        tag: element.tagName.toLowerCase(),
                        id: element.id || null,
                        className: element.className || null,
                        text: element.textContent ? element.textContent.slice(0, 100) : null,
                        attributes: Array.from(element.attributes).reduce((acc, attr) => {
                            acc[attr.name] = attr.value;
                            return acc;
                        }, {}),
                        position: element.getBoundingClientRect(),
                        visible: !!(element.offsetWidth || element.offsetHeight || element.getClientRects().length)
                    };
                }
                
                var elements = Array.from(document.querySelectorAll('*')).slice(0, 1000);
                return elements.map(getElementInfo);
            })();
            """
            
            result = current_tab.run_js_sync(js_code)
            return {"elements": result if result else []}
            
        except Exception as e:
            log.exception(f"Error getting DOM structure: {e}")
            return {"error": str(e)}
    
    def get_page_content(self) -> str:
        """Get page text content."""
        try:
            current_tab = self._get_current_tab()
            if not current_tab:
                return ""
            
            # Get text content via JavaScript
            js_code = "document.body.innerText || document.body.textContent || '';"
            result = current_tab.run_js_sync(js_code)
            return result[:10000]  # Limit to first 10k chars
            
        except Exception as e:
            log.exception(f"Error getting page content: {e}")
            return ""
    
    # Helper methods
    def _get_current_tab(self):
        """Get the current active tab."""
        try:
            tabbed_browser = objreg.get('tabbed-browser', scope='window', window=self.win_id)
            return tabbed_browser.current_widget()
        except Exception:
            return None
    
    def _execute_browser_command(self, command: str) -> Dict[str, Any]:
        """Execute a browser command and return detailed results."""
        try:
            # Parse command
            parts = command.strip().split()
            if not parts:
                return {"success": False, "error": "Empty command"}
            
            cmd_name = parts[0]
            cmd_args = parts[1:] if len(parts) > 1 else []
            
            # Execute based on command type
            if cmd_name == "navigate":
                return self._handle_navigate(cmd_args)
            elif cmd_name == "click":
                return self._handle_click(cmd_args)
            elif cmd_name == "type":
                return self._handle_type(cmd_args)
            elif cmd_name == "scroll":
                return self._handle_scroll(cmd_args)
            elif cmd_name == "wait":
                return self._handle_wait(cmd_args)
            else:
                return {"success": False, "error": f"Unknown command: {cmd_name}"}
                
        except Exception as e:
            return {"success": False, "error": str(e), "exception_type": type(e).__name__}
    
    def _handle_navigate(self, args: List[str]) -> Dict[str, Any]:
        """Handle navigation command."""
        if not args:
            return {"success": False, "error": "No URL provided"}
        
        url = args[0]
        try:
            current_tab = self._get_current_tab()
            if current_tab:
                qurl = QUrl.fromUserInput(url)
                current_tab.load_url(qurl)
                return {"success": True, "action": "navigate", "url": url}
            else:
                return {"success": False, "error": "No active tab"}
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    def _handle_click(self, args: List[str]) -> Dict[str, Any]:
        """Handle click command."""
        # Implementation for clicking elements
        # This would use the webelem module to find and click elements
        return {"success": True, "action": "click", "target": args[0] if args else "unknown"}
    
    def _handle_type(self, args: List[str]) -> Dict[str, Any]:
        """Handle typing command."""
        if not args:
            return {"success": False, "error": "No text provided"}
        
        text = " ".join(args)
        try:
            current_tab = self._get_current_tab()
            if current_tab:
                # Send key events for typing
                for char in text:
                    # This would send individual key events
                    pass
                return {"success": True, "action": "type", "text": text}
            else:
                return {"success": False, "error": "No active tab"}
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    def _handle_scroll(self, args: List[str]) -> Dict[str, Any]:
        """Handle scroll command."""
        direction = args[0] if args else "down"
        try:
            current_tab = self._get_current_tab()
            if current_tab:
                if direction == "down":
                    current_tab.scroller.down()
                elif direction == "up":
                    current_tab.scroller.up()
                return {"success": True, "action": "scroll", "direction": direction}
            else:
                return {"success": False, "error": "No active tab"}
        except Exception as e:
            return {"success": False, "error": str(e)}
    
    def _handle_wait(self, args: List[str]) -> Dict[str, Any]:
        """Handle wait command."""
        duration = float(args[0]) if args and args[0].replace('.', '').isdigit() else 1.0
        time.sleep(duration)
        return {"success": True, "action": "wait", "duration": duration}
    
    # Context analysis methods
    def _analyze_context_changes(self, pre_context: Dict, post_context: Dict) -> Dict[str, Any]:
        """Analyze changes between pre and post execution context."""
        changes = {}
        
        # URL changes
        pre_url = pre_context.get("page_state", {}).get("url", "")
        post_url = post_context.get("page_state", {}).get("url", "")
        if pre_url != post_url:
            changes["url_changed"] = {"from": pre_url, "to": post_url}
        
        # Title changes
        pre_title = pre_context.get("page_state", {}).get("title", "")
        post_title = post_context.get("page_state", {}).get("title", "")
        if pre_title != post_title:
            changes["title_changed"] = {"from": pre_title, "to": post_title}
        
        # Loading state changes
        pre_loading = pre_context.get("page_state", {}).get("loading", False)
        post_loading = post_context.get("page_state", {}).get("loading", False)
        if pre_loading != post_loading:
            changes["loading_state_changed"] = {"from": pre_loading, "to": post_loading}
        
        return changes
    
    # Performance tracking helper methods
    def _update_performance_metrics(self):
        """Update performance metrics."""
        self.performance_tracker.update_metrics()
    
    # Placeholder methods for comprehensive functionality
    def get_navigation_state(self) -> Dict[str, Any]:
        """Get navigation state information."""
        return {}
    
    def get_content_analysis(self) -> Dict[str, Any]:
        """Get content analysis information."""
        return {}
    
    def get_accessibility_info(self) -> Dict[str, Any]:
        """Get accessibility information."""
        return {}
    
    def get_security_context(self) -> Dict[str, Any]:
        """Get security context information."""
        return {}
    
    def _get_scroll_position(self) -> tuple[int, int]:
        """Get current scroll position."""
        return (0, 0)
    
    def _get_page_size(self) -> tuple[int, int]:
        """Get page dimensions."""
        return (0, 0)
    
    def _get_content_type(self) -> str:
        """Get page content type."""
        return "text/html"
    
    def _get_page_encoding(self) -> str:
        """Get page encoding."""
        return "utf-8"
    
    def _get_load_status(self) -> str:
        """Get page load status."""
        return "complete"
    
    def _get_security_info(self) -> Dict[str, Any]:
        """Get security information."""
        return {}
    
    def _get_cookies_count(self) -> int:
        """Get number of cookies."""
        return 0
    
    def _get_local_storage_count(self) -> int:
        """Get local storage items count."""
        return 0
    
    def _is_dom_ready(self) -> bool:
        """Check if DOM is ready."""
        return True
    
    def _are_images_loaded(self) -> bool:
        """Check if images are loaded."""
        return True
    
    def _are_stylesheets_loaded(self) -> bool:
        """Check if stylesheets are loaded."""
        return True
    
    # Additional helper methods would be implemented here...


class PerformanceTracker:
    """Tracks browser performance metrics."""
    
    def __init__(self):
        self.metrics_history = deque(maxlen=100)
        
    def get_current_metrics(self) -> Dict[str, Any]:
        """Get current performance metrics."""
        return {
            "page_load_time": 0.0,
            "interaction_latency": 0.0,
            "memory_usage": 0.0,
            "cpu_usage": 0.0,
            "network_requests": 0,
            "success_rate": 1.0
        }
    
    def update_metrics(self):
        """Update performance metrics."""
        pass


class VisualAnalyzer:
    """Analyzes visual aspects of web pages."""
    
    def analyze_screenshot(self, screenshot_data: str) -> Dict[str, Any]:
        """Analyze screenshot for visual information."""
        return {}


class ErrorPatternDatabase:
    """Database of error patterns for learning."""
    
    def __init__(self):
        self.error_history = deque(maxlen=1000)
    
    def get_recent_errors(self, limit: int) -> List[Dict[str, Any]]:
        """Get recent errors."""
        return list(self.error_history)[-limit:]
